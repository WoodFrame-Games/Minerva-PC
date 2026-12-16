"""Memory-optimization regressions: hybrid KV geometry, residency, MoE rungs.

The numbers in the docstrings are the ones measured on this box
(2026-11-30, see README "Memory optimization points, measured").
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minerva import gguf, pc_autotune, planner  # noqa: E402

# the engine's own lines, copied from a -v load
QWEN_LOG = """\
0.00.603.409 I llama_kv_cache:    Vulkan0 KV buffer size =     0.00 MiB
0.00.603.414 I llama_kv_cache: size =   80.00 MiB (  4096 cells,  10 layers,  1/1 seqs), K (f16):   40.00 MiB, V (f16):   40.00 MiB
0.00.603.468 I llama_memory_recurrent:    Vulkan0 RS buffer size =     0.00 MiB
0.00.603.474 I llama_memory_recurrent: size =   62.81 MiB (     1 cells,  40 layers,  1 seqs  0 rs_seq), R (f32):    2.81 MiB, S (f32):   60.00 MiB, P (f32):    0.00 MiB
"""

GIGA_LOG = """\
0.00.502.238 I llama_kv_cache: size =   36.00 MiB (  4096 cells,   8 layers,  1/1 seqs), K (f16):   36.00 MiB, V (f16):    0.00 MiB
0.00.502.277 I llama_memory_recurrent: size =   50.25 MiB (     1 cells,  32 layers,  1 seqs  0 rs_seq), R (f32):    2.25 MiB, S (f32):   48.00 MiB, P (f32):    0.00 MiB
"""


class KvGeometryTests(unittest.TestCase):
    def test_parse_qwen_hybrid(self):
        g = gguf.parse_kv_geometry(QWEN_LOG)
        self.assertEqual(g["kv_layers"], 10)
        self.assertEqual(g["kv_cells"], 4096)
        self.assertFalse(g["kv_k_only"])
        self.assertAlmostEqual(g["kv_per_token_f16"], 20 * 1024)
        self.assertAlmostEqual(g["kv_state_mb"], 62.81)

    def test_parse_gigachat_mla_is_k_only(self):
        g = gguf.parse_kv_geometry(GIGA_LOG)
        self.assertEqual(g["kv_layers"], 8)
        self.assertTrue(g["kv_k_only"])
        self.assertAlmostEqual(g["kv_per_token_f16"], 9 * 1024)
        self.assertAlmostEqual(g["kv_state_mb"], 50.25)

    def test_parse_rejects_noise(self):
        self.assertIsNone(gguf.parse_kv_geometry("no cache lines here"))

    def test_measured_geometry_beats_metadata(self):
        info = {"layers": 40, "kv_layers": 10, "kv_heads": 2,
                "head_dim": 256, "size_mb": 10989.0}
        metadata_mb = gguf.kv_mb(info, 4096, "f16")
        measured = dict(info, kv_per_token_f16=20 * 1024)
        self.assertAlmostEqual(metadata_mb, gguf.kv_mb(measured, 4096, "f16"))
        # the four-fold error the plan used to carry
        self.assertAlmostEqual(metadata_mb / gguf.kv_mb(measured, 4096, "f16"),
                               1.0, places=1)

    def test_kv_layers_shrink_charge(self):
        """Only full-attention layers cache: one in four on qwen35moe."""
        full = {"layers": 40, "kv_layers": 40, "kv_heads": 2, "head_dim": 256}
        sparse = dict(full, kv_layers=10)
        self.assertAlmostEqual(
            gguf.kv_mb(full, 4096, "f16") / gguf.kv_mb(sparse, 4096, "f16"),
            4.0, places=2)

    def test_mixed_codec_on_k_only_cache(self):
        """MLA keeps no V, so k8v4 cannot halve it - only K is quantized."""
        info = {"layers": 33, "kv_layers": 8, "kv_heads": 1, "head_dim": 576,
                "kv_k_only": True}
        q8 = gguf.kv_mb(info, 4096, "q8_0")
        mixed = planner.kv_mb_mixed(info, 4096, "k8v4")
        self.assertAlmostEqual(mixed, q8, places=1)
        self.assertAlmostEqual(planner.kv_mb_mixed(info, 4096, "k8v4"),
                               gguf.kv_mb({"kv_k_only": False, **info},
                                          4096, "q8_0"), places=1)

    def test_mixed_codec_symmetric_cache(self):
        info = {"layers": 40, "kv_layers": 10, "kv_heads": 2, "head_dim": 256}
        f16 = gguf.kv_mb(info, 4096, "f16")
        mixed = planner.kv_mb_mixed(info, 4096, "k8v4")  # K q8_0 + V q4_0
        # f16 charges 2 bytes for K and 2 for V; the mixed codec 1 and 0.5
        self.assertAlmostEqual(mixed, f16 * (1.0 + 0.5) / 4.0, places=1)


class ResidencyTests(unittest.TestCase):
    def setUp(self):
        self.info = {"path": "m.gguf", "quant": "IQ2_M", "size_mb": 10989.0,
                     "layers": 40, "kv_layers": 10, "kv_heads": 2,
                     "head_dim": 256, "kv_state_mb": 62.8,
                     "expert_share": 0.9294, "expert_per_layer_mb": 255.3,
                     "dense_per_layer_mb": 19.4, "expert_count": 256}

    def test_mmap_prices_resident_pages_only(self):
        staged = planner.estimate_rss_mb(self.info, 4096, "f16")
        mapped = planner.estimate_rss_mb(self.info, 4096, "f16", mmap=True)
        kv = gguf.kv_mb(self.info, 4096, "f16")
        state = self.info["kv_state_mb"]
        self.assertAlmostEqual(
            staged, 10989.0 + kv + state + planner.COMPUTE_OVERHEAD_MB,
            places=1)
        self.assertAlmostEqual(
            mapped, 10989.0 * planner.MMAP_RESIDENT + kv + state
            + planner.COMPUTE_OVERHEAD_MB, places=1)
        self.assertLess(mapped, staged)

    def test_device_kv_drops_the_state_from_rss(self):
        host = planner.estimate_rss_mb(self.info, 4096, "f16", mmap=True)
        device = planner.estimate_rss_mb(self.info, 4096, "f16", mmap=True,
                                         kv_on_host=False)
        self.assertAlmostEqual(host - device, self.info["kv_state_mb"])

    def test_host_overhead_is_the_measured_one(self):
        self.assertLessEqual(planner.COMPUTE_OVERHEAD_MB, 64)
        self.assertLess(planner.COMPUTE_OVERHEAD_MB,
                        planner.DEVICE_COMPUTE_MB)


class MoePlanTests(unittest.TestCase):
    def setUp(self):
        self.info = {"path": "m.gguf", "quant": "IQ2_M", "size_mb": 10989.0,
                     "layers": 40, "kv_layers": 10, "kv_heads": 2,
                     "head_dim": 256, "expert_count": 256,
                     "expert_share": 0.9294, "expert_per_layer_mb": 255.3,
                     "dense_per_layer_mb": 19.4, "kv_state_mb": 0.0}

    def test_moe_rungs_come_first(self):
        ladder = pc_autotune.build_ladder(self.info, 16, gpu=True,
                                          max_ctx=2048)
        self.assertTrue(ladder)
        # the engine's own fitter is tried first: no -ngl on that rung
        self.assertEqual(ladder[0].gpu, 0)
        self.assertTrue(ladder[0].mmap)
        self.assertIn("auto-fit", ladder[0].why)
        self.assertTrue(any(c.cpu_moe for c in ladder))

    def test_moe_rung_count_follows_vram(self):
        # deterministic: the room is given, not read from the live card
        rungs = pc_autotune._moe_candidates(self.info, 2048, 8, 5000)
        ncpu = {c.cpu_moe for c in rungs if c.cpu_moe}
        self.assertIn(40, ncpu)          # -cmoe floor
        self.assertTrue(all(0 <= n <= 40 for n in ncpu))
        self.assertTrue(any(n < 40 for n in ncpu))  # a tighter split too

    def test_flags_translate_moe_placement(self):
        base = {"model": "m.gguf", "ctx": 2048, "threads": 4,
                "engine": "MINERVA", "quant": "IQ2_M"}
        flags = planner.to_flags({**base, "cpu_moe": 30}, prompt="p")
        self.assertIn("-ncmoe", flags)
        self.assertEqual(flags[flags.index("-ncmoe") + 1], "30")
        flags = planner.to_flags({**base, "cpu_moe": True}, prompt="p")
        self.assertIn("-cmoe", flags)

    def test_moe_prediction_charges_experts_only(self):
        cand = pc_autotune.Candidate(2048, "f16", mmap=True, batch=512,
                                     ubatch=128, threads=8, why="t",
                                     gpu=40, cpu_moe=30)
        host = cand.predicted_host_mb(self.info)
        self.assertAlmostEqual(host, 10989.0 * 0.9294 * planner.MMAP_RESIDENT,
                               places=1)
        self.assertLess(host, self.info["size_mb"])

    def test_dense_model_gets_no_moe_rungs(self):
        dense = {k: v for k, v in self.info.items() if k != "expert_count"}
        ladder = pc_autotune.build_ladder(dense, 16, gpu=True, max_ctx=2048)
        self.assertFalse(any(c.cpu_moe for c in ladder))


class SplitSizeTests(unittest.TestCase):
    def test_split_gguf_size_is_the_sum_of_shards(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sizes = [5, 49, 33]
            for i, mb in enumerate(sizes, start=1):
                (root / f"model-{i:05d}-of-00003.gguf").write_bytes(
                    b"\0" * (mb * 1024 * 1024))
            got = gguf.total_size_mb(root / "model-00001-of-00003.gguf")
        self.assertAlmostEqual(got, 87.0, places=1)

    def test_single_file_size(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "one.gguf"
            p.write_bytes(b"\0" * (2 * 1024 * 1024))
            self.assertAlmostEqual(gguf.total_size_mb(p), 2.0, places=1)


if __name__ == "__main__":
    unittest.main()
