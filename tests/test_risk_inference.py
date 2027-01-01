"""Shared app/evaluator pipeline tests with mocked neural inference."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.risk_inference import predict_risk
from eval_risk_dialogues import ROOT, classification_metrics, load_cases, summarize
from src.consistency import extract_patient_text


class FakeInputs(dict):
    def __init__(self, tokens):
        super().__init__(input_ids=SimpleNamespace(shape=(1, tokens)))

    def to(self, _device):
        return self


class FakeTokenizer:
    def __init__(self, tokens):
        self.tokens = tokens
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return FakeInputs(self.tokens)


TEXT = "I feel calm and well today and am here simply to discuss my normal routine with you."


class RiskInferenceTests(unittest.TestCase):
    @patch("src.risk_inference._score_tokens", return_value=(0.1, 0.7, 0.2))
    def test_scoring_patient_only_without_truncation(self, scoring):
        tok = FakeTokenizer(40)
        r = predict_risk("Doctor: I feel overwhelmed.\nPatient: " + TEXT, tok, object(), "cpu")
        self.assertEqual(r.predicted, 1)
        self.assertEqual(r.scores, (0.1, 0.7, 0.2))
        self.assertEqual(tok.calls, [(TEXT, {"return_tensors":"pt","truncation":False})])
        scoring.assert_called_once()

    @patch("src.risk_inference._score_tokens")
    def test_no_class_for_unattributed_or_short(self, scoring):
        tok = FakeTokenizer(40)
        self.assertEqual(predict_risk("Doctor: " + TEXT, tok, object(), "cpu").reason, "unattributed")
        self.assertEqual(predict_risk("Patient: I want to die.", tok, object(), "cpu").reason, "too_short")
        self.assertEqual(tok.calls, [])
        scoring.assert_not_called()

    @patch("src.risk_inference._score_tokens")
    def test_no_silent_truncation(self, scoring):
        r = predict_risk("Patient: " + TEXT, FakeTokenizer(129), object(), "cpu")
        self.assertEqual(r.reason, "too_long")
        self.assertIsNone(r.predicted)
        scoring.assert_not_called()

    @patch("src.risk_inference._score_tokens", return_value=(0.3, 0.7))
    def test_invalid_output(self, _scoring):
        r = predict_risk("Patient: " + TEXT, FakeTokenizer(40), object(), "cpu")
        self.assertEqual(r.reason, "invalid_scores")
        self.assertIsNone(r.predicted)


class EvaluationTests(unittest.TestCase):
    def test_benchmark_balance_and_eligibility(self):
        cases = load_cases(ROOT / "tests" / "risk_dialogue_cases.json")
        selected = [x for x in cases if x["group"] == "new_synthetic"]
        self.assertEqual({i:sum(c["expected"]==i for c in selected) for i in (0,1,2)}, {0:10,1:10,2:10})
        self.assertTrue(all(len(extract_patient_text(c["dialogue"])[0].split()) >= 15 for c in selected))
        self.assertEqual(len(cases), len(set(c["id"] for c in cases)))

    def test_metrics_count_abstentions_and_false_alerts(self):
        rows = [{"expected":0,"predicted":0}, {"expected":1,"predicted":2}, {"expected":2,"predicted":None}]
        m = classification_metrics(rows)
        self.assertEqual(m["correct"], 1)
        self.assertEqual(m["classified"], 2)
        self.assertEqual(m["neutral_predicted_distress_or_crisis"], 1)
        self.assertEqual(m["confusion_with_abstention"]["2"]["abstention"], 1)
        self.assertAlmostEqual(m["macro_f1_including_abstentions"], 1/3)


if __name__ == "__main__":
    unittest.main()
