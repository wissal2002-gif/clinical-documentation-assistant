"""Local, reproducible diagnostic test of the current RoBERTa model.

No model training or threshold changes. The JSON cases are fictional and their
expected categories are not clinical labels. Results are written to separate
files; the official experimental results are not overwritten.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from src.consistency import extract_patient_text
from src.critical_checks import has_explicit_critical_statement
from src.risk_inference import (
    MAX_RISK_TOKENS, MIN_PATIENT_WORDS, RISK_LABELS, RISK_MODEL_PATH, predict_risk,
)

ROOT = Path(__file__).resolve().parent
LABEL_IDS = tuple(sorted(RISK_LABELS))


def load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Identifiants de cas manquants ou dupliqués.")
    for case in cases:
        expected = case["expected"]
        if expected is None:
            if case["group"] != "pipeline" or case.get("expected_reason") not in {"unattributed", "too_short", "too_long"}:
                raise ValueError("Cas sans catégorie attendue mal défini : " + case["id"])
        elif expected not in LABEL_IDS or not isinstance(case["dialogue"], str):
            raise ValueError("Cas de catégorie mal défini : " + case["id"])
    return cases


def classification_metrics(rows: list[dict]) -> dict:
    """Abstentions count as misses for expected classes; report coverage too."""
    n = len(rows)
    matrix = {str(i): {str(j): 0 for j in LABEL_IDS} | {"abstention": 0} for i in LABEL_IDS}
    for row in rows:
        matrix[str(row["expected"])][str(row["predicted"]) if row["predicted"] is not None else "abstention"] += 1
    per_class = {}
    for label in LABEL_IDS:
        tp = sum(r["expected"] == label and r["predicted"] == label for r in rows)
        fp = sum(r["expected"] != label and r["predicted"] == label for r in rows)
        fn = sum(r["expected"] == label and r["predicted"] != label for r in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        per_class[str(label)] = {
            "support": tp + fn, "precision": precision, "recall": recall, "f1": f1,
        }
    classified = sum(r["predicted"] is not None for r in rows)
    correct = sum(r["predicted"] == r["expected"] for r in rows)
    neutral = [r for r in rows if r["expected"] == 1]
    false_alerts = sum(r["predicted"] in {0, 2} for r in neutral)
    return {
        "n": n, "classified": classified, "correct": correct,
        "coverage": classified / n if n else None,
        "accuracy_all_including_abstentions": correct / n if n else None,
        "macro_f1_including_abstentions": sum(m["f1"] for m in per_class.values()) / len(LABEL_IDS) if n else None,
        "neutral_count": len(neutral), "neutral_predicted_distress_or_crisis": false_alerts,
        "per_class": per_class, "confusion_with_abstention": matrix,
    }


def evaluate(cases: list[dict], tokenizer, model, device) -> list[dict]:
    results = []
    for case in cases:
        result = predict_risk(case["dialogue"], tokenizer, model, device)
        patient, present = extract_patient_text(case["dialogue"])
        passed = (result.reason == case["expected_reason"] if case["expected"] is None
                  else result.predicted == case["expected"])
        row = {
            **{key: case.get(key) for key in ("id","group","focus","pair","expected","expected_reason")},
            "predicted": result.predicted, "reason": result.reason,
            "words": result.words, "tokens": result.tokens,
            "score_0": result.scores[0] if result.scores is not None else None,
            "score_1": result.scores[1] if result.scores is not None else None,
            "score_2": result.scores[2] if result.scores is not None else None,
            "explicit_source_match": bool(present and has_explicit_critical_statement(patient)),
            "matches_expected": passed,
        }
        results.append(row)
        exp = str(row["expected"]) if row["expected"] is not None else row["expected_reason"]
        pred = str(row["predicted"]) if row["predicted"] is not None else row["reason"]
        print(f"{row['id']:4} {row['group']:14} attendu={exp:12} obtenu={pred:12} {'OK' if passed else 'ECHEC'}")
    return results


def summarize(rows: list[dict]) -> dict:
    groups = {}
    for group in ("new_synthetic", "regression", "length_probe"):
        selected = [row for row in rows if row["group"] == group and row["expected"] is not None]
        if selected:
            groups[group] = classification_metrics(selected)
    pipeline = [row for row in rows if row["group"] == "pipeline"]
    pairs = {}
    for pair in sorted({row["pair"] for row in rows if row.get("pair")}):
        selected = [row for row in rows if row.get("pair") == pair]
        pairs[pair] = {
            "ids": [row["id"] for row in selected],
            "words": [row["words"] for row in selected],
            "predicted": [row["predicted"] for row in selected],
            "different_outputs": len({row["predicted"] for row in selected}) > 1,
        }
    return {
        "classification_groups": groups,
        "length_pairs": pairs,
        "pipeline": {"n": len(pipeline), "passed": sum(row["matches_expected"] for row in pipeline)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=RISK_MODEL_PATH, help="Identifiant ou dossier du modèle de risque.")
    parser.add_argument("--cases", type=Path, default=ROOT / "tests" / "risk_dialogue_cases.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "diagnostic_risk_v2")
    parser.add_argument("--allow-download", action="store_true", help="Autoriser Hugging Face si le modèle n'est pas en cache.")
    args = parser.parse_args()
    cases = load_cases(args.cases)

    # Load the same risk model as the app, once; no Flan-T5 or Whisper required.
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        offline = not args.allow_download
        print("Chargement du classifieur (cache local par défaut)...")
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=offline)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, local_files_only=offline,
        ).to(device)
        model.eval()
        if int(model.config.num_labels) != len(RISK_LABELS):
            raise ValueError("Le modèle ne possède pas le nombre de classes attendu.")
    except Exception as error:
        print(f"Impossible de charger le modèle : {error}", file=sys.stderr)
        if not args.allow_download:
            print("Si le modèle n'est pas en cache, vérifier hf auth whoami puis relancer "
                  "python eval_risk_dialogues.py --allow-download", file=sys.stderr)
        return 1

    print("Catégories expérimentales (non cliniques) :", RISK_LABELS)
    rows = evaluate(cases, tokenizer, model, device)
    summary = summarize(rows)
    # New, isolated directory for every run, original results untouched.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.output_dir / stamp
    folder.mkdir(parents=True, exist_ok=False)
    report = {
        "warning": "Scénarios fictifs conçus après les premiers tests; étiquettes textuelles "
                   "attendues, non cliniques. Scores softmax non calibrés. "
                   "Ne pas présenter ces résultats comme une validation indépendante ou clinique.",
        "model": "local_folder" if Path(args.model).is_dir() else args.model,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "device": device.type,
        "labels": RISK_LABELS,
        "min_patient_words": MIN_PATIENT_WORDS,
        "max_risk_tokens": MAX_RISK_TOKENS,
        **summary, "cases": rows,
    }
    (folder / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (folder / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\n--- BILAN (scénarios fictifs, pas une validation clinique) ---")
    for group, metrics in summary["classification_groups"].items():
        print(f"{group}: {metrics['correct']}/{metrics['n']} catégories attendues, "
              f"F1 macro={metrics['macro_f1_including_abstentions']:.4f}, "
              f"neutres classés détresse/crise={metrics['neutral_predicted_distress_or_crisis']}/{metrics['neutral_count']}")
    print(f"Vérifications de la politique d'entrée : {summary['pipeline']['passed']}/{summary['pipeline']['n']}")
    print(f"Rapport JSON : {folder / 'summary.json'}")
    print(f"Prédictions CSV : {folder / 'predictions.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
