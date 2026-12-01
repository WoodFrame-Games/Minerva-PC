"""Context ladder and spill detector: the parts that make a 1M context
picked instead of merely loadable."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minerva import ctx_plan, pc_autotune  # noqa: E402

GIGA = {
    "path": "gigachat4.gguf", "size_mb": 22175.9, "layers": 33, "kv_layers": 8,
    "kv_heads": 1, "head_dim": 576, "context_length": 1048576,
    "kv_per_token_f16": 9216.0, "kv_k_only": True, "kv_state_mb": 50.3,
    "expert_count": 192, "expert_share": 0.93,
    "expert_per_layer_mb": 630.0, "dense_per_layer_mb": 42.0,
}


class CtxLadderTests(unittest.TestCase):
    def test_rungs_are_descending(self):
        rungs = pc_autotune.ctx_candidates(GIGA, free_vram_mb=4300,
                                            threads=8,
                                            contexts=(32768, 131072, 1048576))
        self.assertTrue(rungs)
        self.assertEqual([r.ctx for r in rungs],
                         sorted([r.ctx for r in rungs], reverse=True))

    def test_bigger_context_shrinks_the_batch(self):
        rungs = pc_autotune.ctx_candidates(GIGA, free_vram_mb=4300,
                                            threads=8,
                                            contexts=(65536, 262144, 1048576))
        self.assertTrue(rungs)
        biggest = max(rungs, key=lambda r: r.ctx)
        smallest = min(rungs, key=lambda r: r.ctx)
        self.assertLess(biggest.ubatch, smallest.ubatch)
        self.assertLessEqual(biggest.ubatch, 512)

    def test_bigger_context_pushes_experts_to_the_host(self):
        rungs = pc_autotune.ctx_candidates(GIGA, free_vram_mb=4300,
                                            threads=8,
                                            contexts=(65536, 1048576))
        big = max(rungs, key=lambda r: r.ctx)
        small = min(rungs, key=lambda r: r.ctx)
        self.assertGreaterEqual(big.cpu_moe, small.cpu_moe)

    def test_no_rung_asks_more_than_the_card_has(self):
        """The co-solve exists for this: the cache and the experts share
        one pool, so a bigger context must not mean a bigger ask."""
        free = 4300.0
        rungs = pc_autotune.ctx_candidates(GIGA, free_vram_mb=free,
                                            threads=8,
                                            contexts=(32768, 131072, 262144,
                                                     524288, 1048576))
        for rung in rungs:
            self.assertLessEqual(rung.vram_request_mb(GIGA), free + 1.0,
                                 msg=rung.label())

    def test_host_kv_is_not_charged_to_the_card(self):
        cand = pc_autotune.Candidate(262144, "q8_0", mmap=True, batch=512,
                                     ubatch=256, threads=8, why="t", gpu=33,
                                     cpu_moe=33)
        cand.kv_offload = False
        without = cand.vram_request_mb(GIGA)
        cand.kv_offload = True
        self.assertGreater(cand.vram_request_mb(GIGA), without)


class CodecFlagTests(unittest.TestCase):
    def test_candidate_config_carries_the_codec(self):
        """The KV codec has to reach the flags - a rung labelled q8_0 that
        silently ran f16 was a real bug."""
        info = {"path": "m.gguf", "quant": "IQ2_M", "size_mb": 10989.0,
                "layers": 40, "kv_layers": 10, "kv_heads": 2, "head_dim": 256}
        cand = pc_autotune.Candidate(2048, "q8_0", mmap=True, batch=512,
                                     ubatch=128, threads=8, why="t", gpu=40)
        cfg = cand.config(info)
        self.assertEqual(cfg["kv_dtype_k"], "q8_0")
        self.assertEqual(cfg["kv_dtype_v"], "q8_0")
        from minerva import planner
        flags = planner.to_flags(cfg, prompt="p")
        self.assertIn("--cache-type-k", flags)
        self.assertIn("--cache-type-v", flags)

    def test_mixed_codec_config(self):
        info = {"path": "m.gguf", "quant": "IQ2_M", "size_mb": 10989.0,
                "layers": 40, "kv_layers": 10, "kv_heads": 2, "head_dim": 256}
        cand = pc_autotune.Candidate(2048, "k8v4", mmap=True, batch=512,
                                     ubatch=128, threads=8, why="t", gpu=40)
        cfg = cand.config(info)
        self.assertEqual(cfg["kv_dtype_k"], "q8_0")
        self.assertEqual(cfg["kv_dtype_v"], "q4_0")


class HostGuardTests(unittest.TestCase):
    def test_rung_that_does_not_fit_is_skipped(self):
        ok, why = pc_autotune.host_guard(16000.0, 12000.0)
        self.assertFalse(ok)
        self.assertIn("host RAM", why)

    def test_rung_that_fits_runs(self):
        ok, why = pc_autotune.host_guard(8000.0, 20000.0)
        self.assertTrue(ok)
        self.assertEqual(why, "")

    def test_guard_keeps_a_margin(self):
        # a rung that exactly fits the free RAM is still refused: the
        # desktop and the page cache need room too
        ok, _ = pc_autotune.host_guard(20000.0 - pc_autotune.HOST_GUARD_MB,
                                       20000.0)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
