"""Minimal GGUF metadata analyzer used by MINERVA.

Reads only the header / KV block / tensor descriptors - never the weight data.
Therefore it is fast even for multi-gigabyte GGUF files.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

MAGIC = b"GGUF"

# general.file_type is llama_ftype (see llama.h), NOT ggml_type.
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0",
    9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
    14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
    36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4",
    40: "Q1_0", 41: "Q2_0", 42: "F8_E4M3",
}
FTYPE_GUESSED = 1024

KV_BYTES_PER_ELEM = {"f16": 2.0, "bf16": 2.0, "f32": 4.0, "q8_0": 1.0, "q4_0": 0.5}


class Reader:
    def __init__(self, fh):
        self.fh = fh
        self.pos = 0

    def read(self, n: int) -> bytes:
        data = self.fh.read(n)
        if len(data) != n:
            raise ValueError(f"unexpected EOF at {self.pos}, wanted {n} bytes")
        self.pos += n
        return data

    def u8(self):  return struct.unpack("<B", self.read(1))[0]
    def i8(self):  return struct.unpack("<b", self.read(1))[0]
    def u16(self): return struct.unpack("<H", self.read(2))[0]
    def i16(self): return struct.unpack("<h", self.read(2))[0]
    def u32(self): return struct.unpack("<I", self.read(4))[0]
    def i32(self): return struct.unpack("<i", self.read(4))[0]
    def f32(self): return struct.unpack("<f", self.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.read(8))[0]
    def i64(self): return struct.unpack("<q", self.read(8))[0]
    def f64(self): return struct.unpack("<d", self.read(8))[0]
    def boolean(self): return bool(self.u8())

    def string(self) -> str:
        length = self.u64()
        if length > 10_000_000:
            raise ValueError(f"implausible string length {length}")
        return self.read(length).decode("utf-8", errors="replace")

    def value(self, vtype: int):
        dispatch = {
            0: self.u8, 1: self.i8, 2: self.u16, 3: self.i16,
            4: self.u32, 5: self.i32, 6: self.f32, 7: self.boolean,
            8: self.string, 10: self.u64, 11: self.i64, 12: self.f64,
        }
        if vtype in dispatch:
            return dispatch[vtype]()
        if vtype == 9:  # array
            elem_type = self.u32()
            count = self.u64()
            if count > 10_000_000:
                raise ValueError(f"implausible array length {count}")
            return [self.value(elem_type) for _ in range(count)]
        raise ValueError(f"unknown GGUF value type {vtype}")


_SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$")


def total_size_mb(path: Path) -> float:
    """Size of the whole model, split GGUFs included.

    A sharded release is a set of sibling files; only the first carries the
    metadata, so reading just that file reported 5 MB for an 82.5 GB model
    and every memory plan built on it was nonsense.
    """
    match = _SPLIT_RE.match(path.name)
    if match:
        stem, _, count, ext = match.groups()
        total = 0
        for i in range(1, int(count) + 1):
            shard = path.parent / f"{stem}-{i:05d}-of-{count}{ext}"
            if shard.is_file():
                total += shard.stat().st_size
        if total:
            return round(total / 1024 / 1024, 1)
    return round(path.stat().st_size / 1024 / 1024, 1)


def analyze(path: str | Path) -> dict:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    with open(path, "rb") as fh:
        r = Reader(fh)
        magic = r.read(4)
        if magic != MAGIC:
            raise ValueError(f"{path}: not a GGUF file (magic={magic!r})")
        version = r.u32()
        tensor_count = r.u64()
        kv_count = r.u64()

        kv: dict = {}
        for _ in range(kv_count):
            key = r.string()
            kv[key] = r.value(r.u32())

        param_count = 0
        expert_params = 0
        lazy_params = 0
        tensor_types: dict[str, int] = {}
        for _ in range(tensor_count):
            name = r.string()  # tensor name
            ndims = r.u32()
            dims = [r.u64() for _ in range(ndims)]
            ttype = r.u32()
            r.u64()  # offset
            product = 1
            for d in dims:
                product *= d
            param_count += product
            # MoE expert tensors are the ones llama.cpp re-places with -cmoe /
            # -ncmoe; counting them separately gives the dense/expert split
            # the memory plan needs (both are quantized differently, so the
            # split is applied to bytes, not params, by the caller)
            if "_exps" in name or "expert" in name:
                expert_params += product
            # per-layer n-gram / engram tables are read on demand by
            # llama.cpp's --lazy-mode: they cost disk, not RAM, so they
            # must not be charged to the dense per-layer budget (Qwen4's
            # table is 14.1 GB of a 36 GB file)
            elif ("per_layer_token_embd" in name or "engram" in name
                  or "ple_" in name):
                lazy_params += product
            tensor_types[str(ttype)] = tensor_types.get(str(ttype), 0) + 1

    arch = str(kv.get("general.architecture", "unknown"))
    p = arch + "."
    head_count = int(kv.get(p + "attention.head_count", 1) or 1)
    kv_heads = int(kv.get(p + "attention.head_count_kv", head_count) or head_count)
    head_dim = int(kv.get(p + "attention.key_length", 0) or 0)
    value_dim = int(kv.get(p + "attention.value_length", 0) or 0)
    if not head_dim:
        head_dim = value_dim
    if not head_dim and head_count:
        head_dim = int(kv.get(p + "embedding_length", head_count)) // head_count
    sliding_window = int(kv.get(p + "attention.sliding_window", 0) or 0)
    # Hybrid stacks (GatedDeltaNet, Mamba, GigaChat GDN) keep a recurrent
    # state instead of a per-token KV cache in most layers; the cache only
    # costs what the full-attention layers use.
    interval = int(kv.get(p + "full_attention_interval", 0) or 0)
    layer_types = kv.get(p + "attention.layer_types") or []
    has_ssm = any(k.startswith(p + "ssm.") for k in kv)

    layers = int(kv.get(p + "block_count", 0) or 0)
    ctx = int(kv.get(p + "context_length", 0) or 0)
    raw_ftype = kv.get("general.file_type")
    file_type = (int(raw_ftype) & ~FTYPE_GUESSED) if raw_ftype is not None else None
    size_mb = total_size_mb(path)

    if layer_types:
        kv_layers = sum(1 for t in layer_types
                        if "full" in str(t) or "attention" in str(t))
    elif interval > 0:
        kv_layers = (layers + interval - 1) // interval
    else:
        kv_layers = layers
    kv_layers = max(1, min(layers or 1, kv_layers))

    expert_share = round(expert_params / param_count, 4) if param_count else 0.0
    lazy_share = round(lazy_params / param_count, 4) if param_count else 0.0
    # the weights that a memory plan has to place: the file minus the
    # tables the engine streams from disk
    resident_mb = round(size_mb * (1.0 - lazy_share), 1)
    dense_share = max(0.0, 1.0 - expert_share - lazy_share)
    return {
        "path": str(path),
        "size_mb": size_mb,
        "gguf_version": version,
        "architecture": arch,
        "quant": FILE_TYPES.get(file_type, "unknown"),
        "file_type": file_type,
        "params": param_count,
        "params_b": round(param_count / 1e9, 3),
        "expert_count": int(kv.get(p + "expert_count", 0) or 0),
        "expert_params": expert_params,
        "lazy_params": lazy_params,
        "expert_share": expert_share,
        "lazy_share": lazy_share,
        "resident_mb": resident_mb,
        "lazy_mb": round(size_mb * lazy_share, 1),
        "dense_per_layer_mb": round(size_mb * dense_share
                                    / max(1, layers), 1),
        "expert_per_layer_mb": round(size_mb * expert_share
                                     / max(1, layers), 1),
        "layers": layers,
        "kv_layers": kv_layers,
        "full_attention_interval": interval,
        "has_ssm": has_ssm,
        "context_length": ctx,
        "embedding_length": int(kv.get(p + "embedding_length", 0) or 0),
        "head_count": head_count,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "feed_forward_length": int(kv.get(p + "feed_forward_length", 0) or 0),
        "rope_dimension_count": int(kv.get(p + "rope.dimension_count", 0) or 0),
        "sliding_window": sliding_window,
        "value_head_dim": value_dim,
        "tensor_count": tensor_count,
        "kv_per_token_bytes_f16": kv_bytes(info={
            "layers": layers, "kv_layers": kv_layers,
            "kv_heads": kv_heads, "head_dim": head_dim
        }, ctx=1, dtype="f16"),
        "kv_per_token_bytes_q8_0": kv_bytes(info={
            "layers": layers, "kv_layers": kv_layers,
            "kv_heads": kv_heads, "head_dim": head_dim
        }, ctx=1, dtype="q8_0"),
        "tensor_types": tensor_types,
    }


def kv_bytes_mixed(info: dict, ctx: int, kv_k: str, kv_v: str) -> int:
    """KV cache bytes for separate K and V codecs.

    A measured geometry wins (see ``kv_bytes``); with one, half of the
    per-token figure is K and half is V - unless the cache is K-only
    (MLA), where V does not exist and a mixed codec's saving vanishes.
    """
    measured = info.get("kv_per_token_f16")
    if measured:
        ratio_k = KV_BYTES_PER_ELEM.get(kv_k, 2.0) / 2.0
        if info.get("kv_k_only"):
            return int(measured * ctx * ratio_k)
        ratio_v = KV_BYTES_PER_ELEM.get(kv_v, 2.0) / 2.0
        return int(measured / 2.0 * ctx * (ratio_k + ratio_v))
    kv_layers = int(info.get("kv_layers") or info.get("layers") or 0)
    elems = kv_layers * ctx * info["kv_heads"] * info["head_dim"]
    total = elems * KV_BYTES_PER_ELEM.get(kv_k, 2.0)
    if not info.get("kv_k_only"):
        total += elems * KV_BYTES_PER_ELEM.get(kv_v, 2.0)
    return int(total)


def kv_bytes(info: dict, ctx: int, dtype: str = "q8_0") -> int:
    """Size of the KV cache for a given context length.

    A measured geometry (``kv_per_token_f16``, from the engine's own
    ``llama_kv_cache: size = ... (N cells, L layers)`` line) wins over the
    metadata formula: it already knows which layers carry a cache (hybrid
    stacks) and whether V exists at all (MLA keeps K only).

    Without it, only the full-attention layers are counted - a
    qwen35moe stack caches 1 layer in 4, and charging all 40 made the
    planner over-estimate the cache 4x (320 MB predicted vs 80 MiB real
    at ctx 4096) and cap context four times too early.
    """
    return kv_bytes_mixed(info, ctx, dtype, dtype)


def kv_mb(info: dict, ctx: int, dtype: str = "q8_0") -> float:
    return round(kv_bytes(info, ctx, dtype) / 1024 / 1024, 1)


_KV_SIZE_RE = re.compile(
    r"llama_kv_cache: size =\s*([\d.]+) MiB \(\s*(\d+) cells,\s*(\d+) layers"
    r".*?K \([^)]*\):\s*([\d.]+) MiB,\s*V \([^)]*\):\s*([\d.]+) MiB", re.S)
_REC_RE = re.compile(r"llama_memory_recurrent: size =\s*([\d.]+) MiB")


def parse_kv_geometry(text: str) -> dict | None:
    """Parse a llama.cpp verbose log into a KV geometry record.

    Two lines carry everything: the cache's total/cells/layer count and
    the recurrent state (DeltaNet/SSM) that lives beside it.
    """
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text or "")
    rows = [(float(m.group(1)), int(m.group(2)), int(m.group(3)),
             float(m.group(4)), float(m.group(5)))
            for m in _KV_SIZE_RE.finditer(clean)]
    if not rows:
        return None
    kv_mb_value, cells, n_layers, k_mb, v_mb = max(rows, key=lambda r: r[0])
    if cells <= 0:
        return None
    rec = [float(m.group(1)) for m in _REC_RE.finditer(clean)]
    return {
        "kv_layers": n_layers,
        "kv_cells": cells,
        "kv_mb": kv_mb_value,
        "kv_k_mb": k_mb,
        "kv_v_mb": v_mb,
        "kv_k_only": v_mb <= 0.0,
        "kv_state_mb": max(rec) if rec else 0.0,
        "kv_per_token_f16": kv_mb_value * 1024 * 1024 / cells,
    }


def probe_kv_geometry(model: str, bin_path: str, *, ctx: int = 128,
                      timeout: int = 900) -> dict | None:
    """Read the engine's own KV geometry from one tiny verbose load.

    The GGUF metadata does not always say which layers carry a cache
    (GigaChat4: 8 of 33) or whether V exists (MLA keeps K only), but the
    engine prints it: ``llama_kv_cache: size = 36.00 MiB (4096 cells,
    8 layers), K (f16): 36.00 MiB, V (f16): 0.00 MiB``. One load at ctx
    128 costs a header read, not a full page-in.
    """
    import subprocess

    try:
        out = subprocess.run(
            [bin_path, "-m", model, "-c", str(max(128, ctx)), "-n", "0",
             "-v", "--no-warmup", "-st"],
            capture_output=True, text=True, errors="replace", timeout=timeout)
        return parse_kv_geometry((out.stdout or "") + "\n" + (out.stderr or ""))
    except Exception:
        return None


def apply_kv_geometry(info: dict, geometry: dict) -> dict:
    """Fold a measured geometry into an analyze() result (in place)."""
    info["kv_layers"] = geometry["kv_layers"]
    info["kv_per_token_f16"] = geometry["kv_per_token_f16"]
    info["kv_k_only"] = bool(geometry.get("kv_k_only"))
    info["kv_state_mb"] = round(geometry["kv_state_mb"], 1)
    info["kv_measured_at_ctx"] = geometry["kv_cells"]
    info["kv_per_token_bytes_f16"] = int(geometry["kv_per_token_f16"])
    info["kv_per_token_bytes_q8_0"] = int(geometry["kv_per_token_f16"] / 2)
    return info


if __name__ == "__main__":
    import sys
    print(json.dumps(analyze(sys.argv[1]), indent=2, ensure_ascii=False))
