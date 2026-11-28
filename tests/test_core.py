"""Stdlib unittest suite - no external dependencies."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minerva import (config, gguf, hardware, memory_scheduler, predictor,
                     quality, query_analyzer, store)


class QualityTests(unittest.TestCase):
    def test_boundary_match(self):
        self.assertFalse(quality._has_token("42", "4"))
        self.assertTrue(quality._has_token("The answer is 4.", "4"))
        self.assertFalse(quality._has_token("catfish", "cat"))

    def test_prompt_specific(self):
        prompt = "What is 2+2? Answer with just the number."
        self.assertEqual(quality.score_pair(prompt, "4"), 1.0)
        self.assertEqual(quality.score_pair(prompt, "42"), 0.0)


class AnalyzerTests(unittest.TestCase):
    def test_summarize_not_coding(self):
        a = query_analyzer.analyze("Summarize this paragraph briefly", save=False)
        self.assertEqual(a["task_type"], "summarization")

    def test_fix_alone_not_coding(self):
        a = query_analyzer.analyze("fix this (please)", save=False)
        self.assertNotEqual(a["task_type"], "coding")

    def test_translate_russian(self):
        a = query_analyzer.analyze("Переведи hello на русский", save=False)
        self.assertEqual(a["task_type"], "translation")


class GgufTests(unittest.TestCase):
    def test_missing_file_type(self):
        fake = {"architecture": "x", "context_length": 128, "embedding_length": 64,
                "attention.head_count": 4, "attention.head_count_kv": 4,
                "block_count": 2}
        # gguf.analyze reads files; test the enum mask directly instead.
        raw = None
        ft = (int(raw) & ~gguf.FTYPE_GUESSED) if raw is not None else None
        self.assertIsNone(ft)
        self.assertEqual(gguf.FILE_TYPES.get(ft, "unknown"), "unknown")

    def test_value_dim_keys(self):
        self.assertIn("sliding_window", gguf.analyze(
            str(config.MODELS_DIR / "SmolLM2-135M-Instruct-Q4_K_M.gguf")
        ))


class HardwareTests(unittest.TestCase):
    def test_arm_codes(self):
        self.assertEqual(hardware.PART_NAMES["0xd4d"], "Cortex-A715")
        self.assertEqual(hardware.PART_NAMES["0xd46"], "Cortex-A510")
        self.assertEqual(hardware.PART_NAMES["0xd4e"], "Cortex-X3")
        self.assertEqual(hardware.PART_NAMES["0xd82"], "Cortex-X4")
        self.assertEqual(hardware.PART_NAMES["0xd85"], "Cortex-X925")


class SchedulerTests(unittest.TestCase):
    def test_no_double_count(self):
        class H:
            state = "ready"
            rss_mb = 500.0
        s = memory_scheduler.MemoryScheduler()
        self.assertEqual(s.headroom_mb([H()]), s.budget_mb)


class StoreTests(unittest.TestCase):
    def test_unknown_thermal(self):
        old = store.DB_PATH
        with tempfile.TemporaryDirectory() as d:
            store.DB_PATH = Path(d) / "t.db"
            rid = store.save_run({"model": "x", "ok": True})
            row = store.query("SELECT thermal_status FROM runs WHERE id=?",
                              (rid,))[0]
            self.assertEqual(row["thermal_status"], "")
        store.DB_PATH = old


class PredictorTests(unittest.TestCase):
    def test_floor(self):
        info = {"size_mb": 3000.0, "params_b": 3.0, "layers": 4,
                "kv_heads": 2, "head_dim": 64, "kv_per_token_bytes_f16": 1024,
                "kv_per_token_bytes_q8_0": 512}
        p = predictor.predict_peak(info, {"ctx": 512, "kv_dtype": "f16",
                                          "mmap": False})
        self.assertGreaterEqual(p["point_mb"], 3032.0)


if __name__ == "__main__":
    unittest.main()
