"""Stdlib unittest suite - no model files and no user database required."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minerva import (config, gguf, hardware, memory_scheduler, predictor,
                     quality, query_analyzer, store)


class IsolatedDB(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_db = store.DB_PATH
        store.DB_PATH = Path(self._tmp.name) / "test.db"
        predictor._CACHE.clear()

    def tearDown(self):
        store.DB_PATH = self._old_db
        self._tmp.cleanup()
        predictor._CACHE.clear()


class QualityTests(unittest.TestCase):
    def test_numeric_boundary(self):
        self.assertFalse(quality._has_token("42", "4"))
        self.assertTrue(quality._has_token("The answer is 4.", "4"))

    def test_stems_and_inflections(self):
        self.assertTrue(quality._has_token("Москва", "москв"))
        self.assertTrue(quality._has_token("вода", "вод"))
        self.assertTrue(quality._has_token("Голубой", "голуб"))
        self.assertTrue(quality._has_token("Rayleigh scattering", "scatter"))

    def test_short_word_boundary(self):
        self.assertFalse(quality._has_token("catfish", "cat"))

    def test_no_prefix_false_positives(self):
        self.assertFalse(quality._has_token("медведи", "мед"))
        self.assertFalse(quality._has_token("водород", "вод"))
        self.assertFalse(quality._has_token("eighteen", "eight"))

    def test_numbers_full_value(self):
        for wrong in ("4.5", "-4", "42"):
            self.assertFalse(quality._has_token(wrong, "4"))
        self.assertTrue(quality._has_token("The answer is 4.", "4"))

    def test_expression_precedence(self):
        p = "What is 2+3*4? Answer with just the number."
        self.assertEqual(quality.score_pair(p, "14"), 1.0)
        self.assertEqual(quality.score_pair(p, "5"), 0.0)

    def test_conflicting_answer_rejected(self):
        p = "What is 12+7? Answer with just the number."
        self.assertEqual(quality.score_pair(p, "12+7 is 20, not 19"), 0.0)
        self.assertEqual(quality.score_pair(p, "4,5"), 0.0)

    def test_fraction_precision(self):
        p = "What is 1/3? Answer with just the number."
        self.assertEqual(quality.score_pair(p, "0.33"), 0.0)
        self.assertEqual(quality.score_pair(p, "1/3"), 1.0)

    def test_unknown_is_none(self):
        self.assertIsNone(quality.score_pair("random unknown question", "hi"))

    def test_arithmetic_generic(self):
        self.assertEqual(
            quality.score_pair("What is 12+7? Answer with just the number.",
                               "19"), 1.0)
        self.assertEqual(
            quality.score_pair("What is 12+7? Answer with just the number.",
                               "42"), 0.0)


class AnalyzerTests(unittest.TestCase):
    def test_summary_variants(self):
        for text in ("Summarize this", "summary please", "Summarization task"):
            self.assertEqual(query_analyzer.analyze(text, save=False)["task_type"],
                             "summarization", text)

    def test_code_fragment(self):
        a = query_analyzer.analyze("x = foo(1); print(x)", save=False)
        self.assertEqual(a["task_type"], "coding")

    def test_translate_russian(self):
        for text in ("Переведи hello на русский",
                     "Сделай перевод на английский"):
            self.assertEqual(query_analyzer.analyze(text, save=False)["task_type"],
                             "translation", text)

    def test_false_translation(self):
        for text in ("Переводчик на свадьбу", "перевод денег на карту"):
            self.assertNotEqual(query_analyzer.analyze(
                text, save=False)["task_type"], "translation", text)

    def test_russian_reasoning_verbs(self):
        for text in ("Объясните это", "Сравните два варианта",
                     "Решите уравнение", "Докажите утверждение"):
            self.assertEqual(query_analyzer.analyze(
                text, save=False)["task_type"], "reasoning", text)

    def test_decided_to_buy_not_reasoning(self):
        a = query_analyzer.analyze("Я решил купить собаку", save=False)
        self.assertNotEqual(a["task_type"], "reasoning")

    def test_fix_alone_not_coding(self):
        a = query_analyzer.analyze("fix this (please)", save=False)
        self.assertNotEqual(a["task_type"], "coding")


class GgufTests(unittest.TestCase):
    def _minimal_gguf(self, path: Path):
        key = "general.architecture".encode()
        value = b"test"
        with open(path, "wb") as fh:
            fh.write(b"GGUF")
            fh.write(struct.pack("<I", 3))
            fh.write(struct.pack("<Q", 0))  # tensors
            fh.write(struct.pack("<Q", 1))  # kv pairs
            fh.write(struct.pack("<Q", len(key)) + key)
            fh.write(struct.pack("<I", 8))  # string
            fh.write(struct.pack("<Q", len(value)) + value)

    def test_missing_file_type(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "minimal.gguf"
            self._minimal_gguf(p)
            info = gguf.analyze(p)
        self.assertEqual(info["quant"], "unknown")
        self.assertEqual(info["architecture"], "test")
        self.assertIn("sliding_window", info)


class HardwareTests(unittest.TestCase):
    def test_arm_codes(self):
        expected = {
            "0xd4d": "Cortex-A715", "0xd46": "Cortex-A510",
            "0xd4e": "Cortex-X3", "0xd82": "Cortex-X4",
            "0xd85": "Cortex-X925",
        }
        for code, name in expected.items():
            self.assertEqual(hardware.PART_NAMES[code], name)


class SchedulerTests(unittest.TestCase):
    def test_no_double_count(self):
        class H:
            state = "ready"
            rss_mb = 500.0
        s = memory_scheduler.MemoryScheduler()
        self.assertEqual(s.headroom_mb([H()]), s.budget_mb)


class StoreTests(IsolatedDB):
    def test_unknown_thermal(self):
        rid = store.save_run({"model": "x", "ok": True})
        row = store.query("SELECT thermal_status FROM runs WHERE id=?", (rid,))[0]
        self.assertEqual(row["thermal_status"], "")


class PredictorTests(IsolatedDB):
    def _sparse_gguf(self, path: Path, size_mb: float = 100.0):
        key = "general.architecture".encode()
        value = b"test"
        with open(path, "wb") as fh:
            fh.write(b"GGUF")
            fh.write(struct.pack("<I", 3))
            fh.write(struct.pack("<Q", 0))
            fh.write(struct.pack("<Q", 1))
            fh.write(struct.pack("<Q", len(key)) + key)
            fh.write(struct.pack("<I", 8))
            fh.write(struct.pack("<Q", len(value)) + value)
            fh.truncate(int(size_mb * 1024 * 1024))

    def test_floor_with_statistics(self):
        models = []
        for name in ("a.gguf", "b.gguf"):
            path = Path(self._tmp.name) / name
            self._sparse_gguf(path)
            models.append(str(path))
            for i in range(8):
                store.save_run({
                    "model": str(path),
                    "config": {"model": str(path), "ctx": 512,
                               "kv_dtype": "f16", "mmap": False,
                               "threads": 2},
                    "peak_rss_mb": 250.0 + i, "ok": True,
                })
        # 120 MB is only 1.2x the largest training model, so the statistical
        # branch (not the analytic fallback) must run and apply the floor.
        info = {"size_mb": 120.0, "params_b": 0.12, "layers": 4,
                "kv_heads": 2, "head_dim": 64,
                "kv_per_token_bytes_f16": 1024,
                "kv_per_token_bytes_q8_0": 512}
        p = predictor.predict_peak(info, {"ctx": 512, "kv_dtype": "f16",
                                          "mmap": False})
        self.assertNotEqual(p["model"], "analytic")
        self.assertGreaterEqual(p["point_mb"], 152.0)

    def test_floor_is_enforced(self):
        # Force the statistical model to predict an absurdly small value;
        # the physical floor must still win.
        from unittest.mock import patch
        predictor._CACHE["fit"] = {
            "model": "knn", "ref_ctx": 2048, "margin_mb": 10.0,
            "samples": 10, "max_model_mb": 200.0,
        }
        info = {"size_mb": 120.0, "params_b": 0.12, "layers": 4,
                "kv_heads": 2, "head_dim": 64,
                "kv_per_token_bytes_f16": 1024,
                "kv_per_token_bytes_q8_0": 512}
        with patch.object(predictor, "_predict_with", return_value=1.0):
            p = predictor.predict_peak(info, {"ctx": 512, "kv_dtype": "f16",
                                              "mmap": False})
        self.assertGreaterEqual(p["point_mb"], 152.0)


if __name__ == "__main__":
    unittest.main()
