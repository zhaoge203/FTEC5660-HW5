"""Offline tests for the editable portion of hw5.py (no API calls)."""

import re
import unittest
from types import SimpleNamespace

import hw5


class FakeLLM:
    def __init__(self, counter, creative=False, learned=True):
        self.counter = counter
        self.creative = creative
        self.learned = learned

    def calls(self):
        return self.counter["calls"]

    def invoke(self, messages, **kwargs):
        self.counter["calls"] += 1
        system = messages[0][1]
        user = messages[1][1]
        if self.creative:
            if self.learned:
                text = ("LEARNED instructions: infer general conventions from the "
                        "corrected examples, calculate precisely, and never round early.")
            else:
                text = ("Rejected instructions: preserve the baseline behaviour and "
                        "make no useful generalization from the supplied examples.")
            return SimpleNamespace(content=text)
        value = float(re.search(r"VALUE=([0-9.]+)", user).group(1))
        if "LEARNED" in system:
            content = '{"formula": "%s", "answer": %s}' % (value, value)
        else:
            content = '{"formula": "0", "answer": 0}'
        return SimpleNamespace(content=content)


def make_items(prefix, count):
    kinds = ["change", "growth", "share", "by how much", "average", "ratio"]
    items = []
    for index in range(count):
        kind = kinds[index % len(kinds)]
        value = float(index + 1)
        items.append({"id": f"{prefix}{index:03d}",
                      "report": f"TABLE\nVALUE={value}",
                      "question": f"A {kind} question for item {index}?",
                      "answer": value})
    return items


class AnswerTests(unittest.TestCase):
    def test_formula_is_calculated_exactly(self):
        counter = {"calls": 0}
        llm = FakeLLM(counter)
        llm.invoke = lambda messages, **kwargs: SimpleNamespace(
            content='{"formula": "(110-102)/102*100", "answer": 7.84}')
        item = {"id": "X", "report": "TABLE", "question": "change"}
        result = hw5.answer(llm, "instructions", item)
        self.assertAlmostEqual(result, 800 / 102)

    def test_invalid_formula_falls_back_to_number(self):
        counter = {"calls": 0}
        llm = FakeLLM(counter)
        llm.invoke = lambda messages, **kwargs: SimpleNamespace(
            content='{"formula": "not arithmetic", "answer": "12.5%"}')
        item = {"id": "X", "report": "TABLE", "question": "change"}
        self.assertEqual(hw5.answer(llm, "instructions", item), 12.5)


class FeedbackTests(unittest.TestCase):
    def test_mistake_sampling_covers_all_six_kinds(self):
        rows = [{"question": f"A {kind} question", "id": str(index)}
                for index, kind in enumerate(
                    ["change", "growth", "share", "by how much",
                     "average", "ratio"] * 5)]
        selected = hw5._stratified_rows(rows, 18, seed=7)
        self.assertEqual(len(selected), 18)
        self.assertEqual(len({hw5._question_kind(row["question"])
                              for row in selected}), 6)

    def test_instruction_wrappers_are_removed(self):
        wrapped = '```text\nInstructions: Calculate precisely and retain evidence-based rules.\n```'
        self.assertEqual(hw5._clean_instructions(wrapped),
                         "Calculate precisely and retain evidence-based rules.")


class LoopTests(unittest.TestCase):
    def test_improvement_is_kept_and_stops_when_learn_is_solved(self):
        counter = {"calls": 0}
        analyst = FakeLLM(counter)
        optimizer = FakeLLM(counter, creative=True, learned=True)
        best, history = hw5.improve(analyst, optimizer,
                                    make_items("L", 6), make_items("C", 8))
        self.assertIn("LEARNED", best)
        self.assertEqual(len(history), 1)
        self.assertTrue(history[0]["kept"])
        self.assertEqual(history[0]["check_score"], 100.0)
        self.assertEqual(counter["calls"], 29)
        self.assertLess(counter["calls"], hw5.MAX_CALLS)

    def test_rejections_keep_baseline_and_stop_within_budget(self):
        counter = {"calls": 0}
        analyst = FakeLLM(counter)
        optimizer = FakeLLM(counter, creative=True, learned=False)
        baseline = hw5.INITIAL_INSTRUCTIONS
        best, history = hw5.improve(analyst, optimizer,
                                    make_items("L", 6), make_items("C", 8))
        self.assertEqual(best, baseline)
        self.assertEqual(len(history), 3)
        self.assertTrue(all(not row["kept"] for row in history))
        self.assertEqual(counter["calls"], 68)
        self.assertLess(counter["calls"], hw5.MAX_CALLS)

    def test_zero_rounds_makes_no_calls(self):
        counter = {"calls": 0}
        analyst = FakeLLM(counter)
        optimizer = FakeLLM(counter, creative=True)
        best, history = hw5.improve(analyst, optimizer, [], [], max_rounds=0)
        self.assertEqual(best, hw5.INITIAL_INSTRUCTIONS)
        self.assertEqual(history, [])
        self.assertEqual(counter["calls"], 0)


if __name__ == "__main__":
    unittest.main()
