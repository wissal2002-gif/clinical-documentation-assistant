"""Shared experimental RoBERTa inference for the app and the test runner.

Do not interpret the raw scores as calibrated clinical probabilities.
No class is assigned when the input is outside the supported limits.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

from src.consistency import extract_patient_text

# Mapping documented in the original app and its training notebook.
RISK_LABELS = {
    0: "Signal de crise possible",
    1: "Aucun signal de détresse marqué",
    2: "Détresse psychologique possible",
}
RISK_MODEL_PATH = os.getenv("RISK_MODEL_PATH", "wissal2003/risk-roberta-base")
MIN_PATIENT_WORDS = 15
MAX_RISK_TOKENS = 128


@dataclass(frozen=True)
class RiskPrediction:
    scores: tuple[float, ...] | None
    reason: str | None
    words: int
    tokens: int | None

    @property
    def predicted(self) -> int | None:
        if self.scores is None:
            return None
        return max(range(len(self.scores)), key=self.scores.__getitem__)


def _score_tokens(model: Any, inputs: Any) -> tuple[float, ...]:
    # Lazy import lets the gate be tested without the heavy neural dependencies.
    import torch
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
        probabilities = torch.softmax(logits, dim=-1).detach().cpu().tolist()
    return tuple(float(p) for p in probabilities)


def predict_risk(dialogue: str, tokenizer: Any, model: Any, device: Any) -> RiskPrediction:
    patient, present = extract_patient_text(dialogue)
    if not present:
        return RiskPrediction(None, "unattributed", 0, None)
    words = len(patient.split())
    if words < MIN_PATIENT_WORDS:
        return RiskPrediction(None, "too_short", words, None)
    inputs = tokenizer(patient, return_tensors="pt", truncation=False)
    tokens = int(inputs["input_ids"].shape[-1])
    if tokens > MAX_RISK_TOKENS:
        return RiskPrediction(None, "too_long", words, tokens)
    scores = _score_tokens(model, inputs.to(device))
    if len(scores) != len(RISK_LABELS) or not all(math.isfinite(p) and 0 <= p <= 1 for p in scores):
        return RiskPrediction(None, "invalid_scores", words, tokens)
    return RiskPrediction(scores, None, words, tokens)
