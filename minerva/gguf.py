"""Minimal GGUF metadata analyzer used by MINERVA.

Reads only the header / KV block / tensor descriptors - never the weight data.
Therefore it is fast even for multi-gigabyte GGUF files.
"""
from __future__ import annotations

import json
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
        tensor_types: dict[str, int] = {}
        for _ in range(tensor_count):
            r.string()  # tensor name
            ndims = r.u32()
            dims = [r.u64() for _ in range(ndims)]
            ttype = r.u32()
            r.u64()  # offset
            product = 1
            for d in dims:
                product *= d
            param_count += product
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

    layers = int(kv.get(p + "block_count", 0) or 0)
    ctx = int(kv.get(p + "context_length", 0) or 0)
    raw_ftype = kv.get("general.file_type")
    file_type = (int(raw_ftype) & ~FTYPE_GUESSED) if raw_ftype is not None else None
    size_mb = round(path.stat().st_size / 1024 / 1024, 1)

    return {
        "path": str(path),
        "size_mb": size_mb,
        "gguf_version": version,
        "architecture": arch,
        "quant": FILE_TYPES.get(file_type, "unknown"),
        "file_type": file_type,
        "params": param_count,
        "params_b": round(param_count / 1e9, 3),
        "layers": layers,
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
            "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim
        }, ctx=1, dtype="f16"),
        "kv_per_token_bytes_q8_0": kv_bytes(info={
            "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim
        }, ctx=1, dtype="q8_0"),
        "tensor_types": tensor_types,
    }


def kv_bytes(info: dict, ctx: int, dtype: str = "q8_0") -> int:
    """Size of K + V cache for a given context length."""
    per_elem = KV_BYTES_PER_ELEM.get(dtype, 2.0)
    return int(2 * info["layers"] * ctx * info["kv_heads"]
               * info["head_dim"] * per_elem)


def kv_mb(info: dict, ctx: int, dtype: str = "q8_0") -> float:
    return round(kv_bytes(info, ctx, dtype) / 1024 / 1024, 1)


if __name__ == "__main__":
    import sys
    print(json.dumps(analyze(sys.argv[1]), indent=2, ensure_ascii=False))
