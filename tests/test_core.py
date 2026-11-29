"""Stdlib unittest suite - no model files and no user database required."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minerva import (config, dialogue, gguf, hardware, memory_scheduler,
                     planner, predictor, quality, query_analyzer, store)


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
        for wrong in ("4.5", "-4", "42", "4,5"):
            self.assertFalse(quality._has_token(wrong, "4"))
        self.assertTrue(quality._has_token("The answer is 4.", "4"))

    def test_expression_precedence(self):
        p = "What is 2+3*4? Answer with just the number."
        self.assertEqual(quality.score_pair(p, "14"), 1.0)
        self.assertEqual(quality.score_pair(p, "5"), 0.0)

    def test_conflicting_answer_rejected(self):
        p = "What is 12+7? Answer with just the number."
        self.assertIsNone(quality.score_pair(p, "12+7 is 20, not 19"))
        self.assertEqual(quality.score_pair(p, "4,5"), 0.0)

    def test_fraction_precision(self):
        p = "What is 1/3? Answer with just the number."
        self.assertEqual(quality.score_pair(p, "0.33"), 0.0)
        self.assertEqual(quality.score_pair(p, "1/3"), 1.0)
        self.assertEqual(quality.score_pair(p, "1/3 is 0.5"), 0.0)

    def test_echoed_expression(self):
        p = "What is 2+2? Answer with just the number."
        for answer in ("2+2=4", "The answer to 2+2 is 4.", "4"):
            self.assertEqual(quality.score_pair(p, answer), 1.0, answer)

    def test_repeated_question_is_not_an_answer(self):
        p = "What is 2+2? Answer with just the number."
        for answer in ("2+2", "2+2 = ?", "I don't know what 2+2 is."):
            self.assertIsNone(quality.score_pair(p, answer), answer)

    def test_russian_arithmetic(self):
        p = "Сколько будет 2+2? Ответь числом."
        self.assertEqual(quality.score_pair(p, "2+2=4"), 1.0)
        self.assertEqual(quality.score_pair(p, "4"), 1.0)

    def test_word_arithmetic_echo(self):
        p = "What is 3 times 3? Answer with just the number."
        self.assertEqual(quality.score_pair(p, "3x3=9"), 1.0)
        self.assertEqual(quality.score_pair(p, "9"), 1.0)

    def test_thousands_separator(self):
        self.assertTrue(quality._has_token("2,000", "2000"))
        self.assertTrue(quality._has_token("2.5", "2.5"))

    def test_fraction_phrased_answer(self):
        p = "What is 1/3? Answer with just the number."
        for answer in ("The answer is 1/3", "It is 1/3.",
                       "It's 1/3", "Ответ: 1/3"):
            self.assertEqual(quality.score_pair(p, answer), 1.0, answer)

    def test_fraction_echo_is_not_an_answer(self):
        p = "What is 1/3? Answer with just the number."
        for answer in ("1/3 = ?", "I don't know what 1/3 is.",
                       "-1/3", "- 1/3", "It is not 1/3", "It isn't 1/3",
                       "Never 1/3", "Definitely not 1/3.",
                       "I cannot compute 1/3.",
                       "I don't know the value of 1/3",
                       "What is 1/3", "1/3 is 0.5"):
            self.assertNotEqual(quality.score_pair(p, answer), 1.0, answer)
        self.assertEqual(quality.score_pair(p, "1/3"), 1.0)

    def test_nonsense_is_failure(self):
        p = "What is 2+2? Answer with just the number."
        for answer in ("@@@@ the the the", "", "Paris Paris Paris"):
            self.assertEqual(quality.score_pair(p, answer), 0.0, answer)

    def test_common_answer_forms(self):
        p = "What is 2+2? Answer with just the number."
        for answer in ("The answer is: 4", "The result is 4",
                       "4\nBecause 2+2=4"):
            self.assertEqual(quality.score_pair(p, answer), 1.0, answer)

    def test_keyword_negation(self):
        p = "What is the capital of France? Answer with one word."
        self.assertEqual(quality.score_pair(p, "It is not Paris"), 0.0)

    def test_quality_label(self):
        self.assertEqual(quality.label(1.0, 1, 4), "1 (1/4)")
        self.assertEqual(quality.label(None, 0, 3), "n/a (0/3)")

    def test_result_equal_to_an_operand(self):
        for expr, result in (("4/2", "2"), ("4-2", "2"), ("6-3", "3"),
                             ("2*1", "2"), ("3*1", "3"), ("0+5", "5"),
                             ("5*5-20", "5"), ("8/4", "2")):
            p = f"What is {expr}? Answer with just the number."
            for answer in (result, f"{expr}={result}"):
                self.assertEqual(quality.score_pair(p, answer), 1.0,
                                 f"{expr}: {answer}")

    def test_free_text_is_unknown(self):
        p = "What is 2+2? Answer with just the number."
        for answer in ("It is not 4", "4 or maybe 5", "2*2=4", "2+2"):
            self.assertIsNone(quality.score_pair(p, answer), answer)
        self.assertEqual(quality.score_pair(p, ""), 0.0)

    def test_decimal_and_thousands(self):
        for expr, answer in (("0.001+0", "0,001"), ("1000+1000", "2,000"),
                             ("1000+1000", "2 000"), ("1.5+1", "2,5")):
            p = f"What is {expr}? Answer with just the number."
            self.assertEqual(quality.score_pair(p, answer), 1.0, answer)

    def test_median_known(self):
        self.assertIsNone(quality.median_known([None, None]))
        self.assertEqual(quality.median_known([None, 1.0, 0.0]), 0.5)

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
                     "Сделай перевод на английский",
                     "Нужен перевод этого текста",
                     "Можешь перевести это"):
            self.assertEqual(query_analyzer.analyze(text, save=False)["task_type"],
                             "translation", text)

    def test_false_translation(self):
        for text in ("Переводчик на свадьбу", "перевод денег на карту",
                     "перевести деньги", "перевести бабушку через дорогу",
                     "Сделай перевод на карту"):
            self.assertNotEqual(query_analyzer.analyze(
                text, save=False)["task_type"], "translation", text)

    def test_translation_phrases(self):
        for text in ("Перевод на английский: кот",
                     "Перевод с французского нужен",
                     "Дай перевод фразы", "Перевод на итальянский",
                     "Сделай перевод на украинский",
                     "Перевод на арабский",
                     "Переведи, пожалуйста, это", "Переведи: hello",
                     "Переведи.", "Нужен перевод", "Переведите это",
                     "Переведи на английский: у меня нет денег",
                     "Переведи это предложение про бабушку",
                     "Переведи текст о средствах защиты",
                     "Переведи слово переводчик на английский",
                     "Как перевести это на английский?",
                     "Помоги перевести текст", "Надо перевести письмо",
                     "Можете перевести это?",
                     "Перевести на английский: кот",
                     "Перевод на иврит", "Перевод на хинди",
                     "Перевод на латынь"):
            self.assertEqual(query_analyzer.analyze(
                text, save=False)["task_type"], "translation", text)

    def test_money_is_not_translation(self):
        for text in ("Можешь перевести деньги?",
                     "Нужен перевод денег на карту",
                     "Нужно перевести бабушку через дорогу",
                     "Переведи мне деньги на карту", "Переведи 500 рублей",
                     "Дай перевод денег", "Нужен перевод средств",
                     "Перевод на другую работу", "Перевод на удалёнку",
                     "перевести часы на зимнее время",
                     "Можешь перевести мне деньги?",
                     "Переведи Пете 500 рублей",
                     "Нужно перевести 500 рублей другу",
                     "перевести стрелки часов",
                     "сделай перевод долларов"):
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

    def test_russian_coding(self):
        a = query_analyzer.analyze("код не компилируется", save=False)
        self.assertEqual(a["task_type"], "coding")

    def test_fix_alone_not_coding(self):
        a = query_analyzer.analyze("fix this (please)", save=False)
        self.assertNotEqual(a["task_type"], "coding")


class SlidingWindowTests(IsolatedDB):
    def _window_gguf(self, path: Path):
        kv = [
            ("general.architecture", 8, b"gemma3"),
            ("gemma3.attention.sliding_window", 4, struct.pack("<I", 512)),
            ("gemma3.block_count", 4, struct.pack("<I", 12)),
            ("gemma3.embedding_length", 4, struct.pack("<I", 512)),
            ("gemma3.attention.head_count", 4, struct.pack("<I", 8)),
            ("gemma3.attention.head_count_kv", 4, struct.pack("<I", 4)),
            ("gemma3.context_length", 4, struct.pack("<I", 8192)),
        ]
        with open(path, "wb") as fh:
            fh.write(b"GGUF")
            fh.write(struct.pack("<I", 3))
            fh.write(struct.pack("<Q", 0))
            fh.write(struct.pack("<Q", len(kv)))
            for key, vtype, value in kv:
                raw = key.encode()
                fh.write(struct.pack("<Q", len(raw)) + raw)
                fh.write(struct.pack("<I", vtype))
                fh.write(value if vtype == 4
                         else struct.pack("<Q", len(value)) + value)

    def test_window_does_not_shrink_budget(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "window.gguf"
            self._window_gguf(p)
            info = gguf.analyze(p)
        self.assertEqual(info["sliding_window"], 512)
        self.assertAlmostEqual(
            predictor._kv_mb_effective(info, 4096, "f16"),
            gguf.kv_mb(info, 4096, "f16"),
        )

    def test_planner_predictor_agree_on_kv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "window.gguf"
            self._window_gguf(p)
            info = gguf.analyze(p)
        cfg = {"model": str(p), "ctx": 4096, "kv_dtype": "f16",
               "mmap": False, "threads": 4}
        predictor._CACHE.clear()
        kv = gguf.kv_mb(info, 4096, "f16")
        est = planner.estimate_rss_mb(info, 4096, "f16")
        self.assertAlmostEqual(
            est, info["size_mb"] + kv + planner.COMPUTE_OVERHEAD_MB, places=1)
        self.assertAlmostEqual(
            predictor._kv_mb_effective(info, 4096, "f16"), kv, places=2)
        pred = predictor.predict_peak(info, cfg, conservative=False)
        self.assertGreaterEqual(pred["point_mb"], info["size_mb"] + kv)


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


class DialogueTests(unittest.TestCase):
    def test_extra_fields_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ctx.json"
            p.write_text(json.dumps({"title": "my data", "k": 1,
                                     "messages": []}), encoding="utf-8")
            dialogue.save(p, [{"role": "user", "content": "hi"}],
                          {"title": "my data", "k": 1})
            raw = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(raw["title"], "my data")
        self.assertEqual(raw["k"], 1)
        self.assertEqual(len(raw["messages"]), 1)

    def test_path_field_does_not_collide(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ctx.json"
            dialogue.save(p, [], {"path": "keep-me"})
            raw = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(raw["path"], "keep-me")


class CheapenTests(IsolatedDB):
    def test_fallback_is_cumulative(self):
        from minerva.unified_controller import UnifiedController
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.gguf"
            GgufTests._minimal_gguf(self, p)
            c = UnifiedController(str(p), adapter=object())
            first = c.config.get("ctx")
            a = c._recommend(force_cheaper=True)
            b = dict(a); c.config = a
            second = c._recommend(force_cheaper=True)
        self.assertLess(a["ctx"], first)
        self.assertLess(second["ctx"], a["ctx"])


class RecoveryTests(IsolatedDB):
    def test_killed_engine_restarts_smaller_ctx(self):
        from minerva.unified_controller import UnifiedController
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.gguf"
            GgufTests._minimal_gguf(self, p)
            class DeadProc:
                pid = 999999

                def poll(self):
                    return 9

            class ServerStub:
                proc = DeadProc()

            class Adapter:
                server = ServerStub()
                proc = None
                binary = "stub"
                calls = 0

                def start(self, cfg):
                    pass

                def generate(self, prompt, n_predict=32, stream=True):
                    Adapter.calls += 1
                    if Adapter.calls == 1:
                        raise OSError("engine process killed")
                    return {"content": "ok", "ok": True, "tps": 10.0,
                            "rss_mb": 100.0, "hwm_mb": 100.0,
                            "vpeak_mb": 1000.0, "ttft_s": 0.1,
                            "prefill_ms": 10.0, "decode_ms": 20.0,
                            "load_s": 0.1}

                def stop(self):
                    pass

            # Inject the adapter: no llama-server binary or engine registry
            # is needed for this unit test.
            c = UnifiedController(str(p), max_restarts=1,
                                  max_session_restarts=2, adapter=Adapter())
            initial = c.config["ctx"]
            c.budget.assess = lambda cfg: {
                "level": "ok", "prediction": {"conservative_mb": 100},
                "budget_mb": 1000, "risk_ratio": 0.1,
                "available_mb": 1000, "cores": 8, "cpu_pct": 0,
                "updated": "",
            }
            result = c.generate("hi", n_predict=4)
            self.assertTrue(result["ok"])
            self.assertLess(c.config["ctx"], initial)
            c.close()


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

    def test_simple_uses_same_base_formula(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.gguf"
            self._sparse_gguf(p, 100.0)
            info = gguf.analyze(p)
            cfg = {"model": str(p), "ctx": 512, "kv_dtype": "f16",
                   "mmap": False, "threads": 4}
            base = predictor._simple_base(info, cfg, "llama-server")
            for _ in range(2):
                store.save_run({
                    "model": str(p), "config": cfg, "engine": "llama-server",
                    "peak_rss_mb": base, "ok": True,
                })
            predictor._CACHE["fit"] = {"model": "simple", "margin_mb": 0.0,
                                       "samples": 2, "max_model_mb": 100.0}
            pred = predictor.predict_peak(info, cfg, conservative=False)
        self.assertAlmostEqual(pred["point_mb"], base, places=1)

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
