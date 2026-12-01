"""Context cost model: the numbers that decide a long-context plan."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minerva import ctx_plan, gguf  # noqa: E402

# measured on this box: GigaChat4, engine-printed geometry
GIGA = {
    "path": "gigachat4.gguf", "size_mb": 22175.9, "layers": 33, "kv_layers": 8,
    "kv_heads": 1, "head_dim": 576, "context_length": 1048576,
    "kv_per_token_f16": 9216.0, "kv_k_only": True, "kv_state_mb": 50.3,
    "expert_count": 192, "expert_share": 0.93,
}

# measured: Qwen3.6-35B-A3B, 10 of 40 layers cache, K and V
QWEN = {
    "path": "qwen.gguf", "size_mb": 10988.9, "layers": 40, "kv_layers": 10,
    "kv_heads": 2, "head_dim": 256, "context_length": 262144,
    "kv_per_token_f16": 20480.0, "kv_state_mb": 62.8,
}


class CostModelTests(unittest.TestCase):
    def test_gigachat_price_per_token(self):
        self.assertAlmostEqual(ctx_plan.bytes_per_token(GIGA, "f16"), 9216.0)
        self.assertAlmostEqual(ctx_plan.bytes_per_token(GIGA, "q8_0"), 4608.0)
        self.assertAlmostEqual(ctx_plan.bytes_per_token(GIGA, "q4_0"), 2304.0)

    def test_cache_at_1m(self):
        self.assertAlmostEqual(ctx_plan.cache_mb(GIGA, 1048576, "f16"),
                               9216.0, places=0)
        self.assertAlmostEqual(ctx_plan.cache_mb(GIGA, 1048576, "q8_0"),
                               4608.0, places=0)
        self.assertAlmostEqual(ctx_plan.cache_mb(GIGA, 1048576, "q4_0"),
                               2304.0, places=0)

    def test_state_is_constant_not_per_token(self):
        one = ctx_plan.total_kv_mb(GIGA, 1024, "q8_0")
        million = ctx_plan.total_kv_mb(GIGA, 1048576, "q8_0")
        self.assertAlmostEqual(million - one,
                               ctx_plan.cache_mb(GIGA, 1048576 - 1024, "q8_0"),
                               places=0)
        self.assertAlmostEqual(ctx_plan.state_mb(GIGA), 50.3)

    def test_affordable_context(self):
        # 3200 MB of VRAM for the cache: q8_0 buys 728k tokens, f16 half
        self.assertAlmostEqual(
            ctx_plan.ctx_affordable(GIGA, 3200, "q8_0") / 1048576, 0.69, places=1)
        self.assertAlmostEqual(
            ctx_plan.ctx_affordable(GIGA, 3200, "f16") / 1048576, 0.34, places=1)

    def test_fit_prefers_context_over_codec_quality(self):
        plan = ctx_plan.fit_context(GIGA, vram_budget_mb=3200,
                                    model_ctx=1048576)
        # 3200 MB buys 1M tokens at q4_0 and 700k at q8_0: context wins
        self.assertEqual(plan["codec"], "q4_0")
        self.assertEqual(plan["ctx"], 1048576)

    def test_fit_quality_mode_keeps_the_fine_codec(self):
        plan = ctx_plan.fit_context(GIGA, vram_budget_mb=3200,
                                    model_ctx=1048576, prefer="quality")
        self.assertEqual(plan["codec"], "f16")
        self.assertLess(plan["ctx"], 1048576)

    def test_fit_falls_back_to_a_coarser_codec(self):
        # a fixed context asks for the finest codec that fits it
        plan = ctx_plan.fit_context(GIGA, vram_budget_mb=2400,
                                    model_ctx=1048576, want_ctx=1048576)
        self.assertEqual(plan["codec"], "q4_0")
        self.assertEqual(plan["ctx"], 1048576)
        # too small even for q4_0 -> the context shrinks
        tight = ctx_plan.fit_context(GIGA, vram_budget_mb=600,
                                     model_ctx=1048576, want_ctx=1048576)
        self.assertEqual(tight["codec"], "q4_0")
        self.assertLess(tight["ctx"], 1048576)
        self.assertGreater(tight["ctx"], 200000)

    def test_fit_respects_the_model_ceiling(self):
        plan = ctx_plan.fit_context(GIGA, vram_budget_mb=100000,
                                    model_ctx=1048576)
        self.assertEqual(plan["ctx"], 1048576)
        self.assertEqual(plan["codec"], "f16")

    def test_qwen_geometry_is_measured_too(self):
        self.assertAlmostEqual(ctx_plan.cache_mb(QWEN, 262144, "f16"),
                               5120.0, places=0)
        self.assertAlmostEqual(ctx_plan.bytes_per_token(QWEN, "q8_0"),
                               10240.0)

    def test_ladder_is_descending(self):
        rows = ctx_plan.ctx_ladder(GIGA, (32768, 131072, 1048576))
        self.assertEqual([r["ctx"] for r in rows], [1048576, 131072, 32768])
        self.assertGreater(rows[0]["total_kv_mb"], rows[-1]["total_kv_mb"])

    def test_metadata_fallback_still_works(self):
        """Without a measured geometry the module falls back to the
        metadata formula, which is conservative rather than absent."""
        raw = {"layers": 33, "kv_layers": 8, "kv_heads": 1, "head_dim": 576}
        self.assertGreater(ctx_plan.bytes_per_token(raw, "f16"), 0)
        self.assertAlmostEqual(
            ctx_plan.bytes_per_token(raw, "f16"),
            gguf.kv_bytes(raw, 1, "f16"), places=0)


if __name__ == "__main__":
    unittest.main()
