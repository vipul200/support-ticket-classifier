"""Offline evaluation + promotion gate for the ticket classifier."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from ticket_classifier import LABELS
from ticket_classifier.model import predict
from ticket_classifier.preprocess import mask_pii

# Declared before training finishes. The model is not saved if any gate fails.
# The ML model's job in the hybrid design is HIGH-PRECISION auto-routing of the
# easy share of traffic; everything below the threshold escalates to the LLM.
# So we gate on precision of what it auto-routes, a minimum useful coverage,
# and a sanity floor for the degraded mode (LLM down -> ML label + human review).
PROMOTION_GATES: dict[str, tuple[str, float]] = {
    "auto_routed_accuracy": ("min", 0.90),
    "auto_routed_coverage": ("min", 0.25),
    "holdout_macro_f1": ("min", 0.60),
}


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% CI for a proportion; honest error bars for small eval sets."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (round(centre - half, 3), round(centre + half, 3))


def evaluate(pipe: Pipeline, texts: list[str], labels: list[str], threshold: float) -> dict:
    preds = [predict(pipe, t) for t in texts]
    y_pred = [p.label for p in preds]
    report = classification_report(labels, y_pred, labels=list(LABELS), output_dict=True,
                                   zero_division=0)
    cm = confusion_matrix(labels, y_pred, labels=list(LABELS))

    confident = [(p.label, y) for p, y in zip(preds, labels) if p.confidence >= threshold]
    coverage = len(confident) / len(labels) if labels else 0.0
    auto_acc = (sum(a == b for a, b in confident) / len(confident)) if confident else 0.0

    curve = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        kept = [(p.label, y) for p, y in zip(preds, labels) if p.confidence >= t]
        curve.append({
            "threshold": t,
            "coverage": round(len(kept) / len(labels), 3),
            "accuracy": round(sum(a == b for a, b in kept) / len(kept), 3) if kept else None,
        })

    errors = [
        {"text": mask_pii(t), "true": y, "pred": p.label, "confidence": round(p.confidence, 3)}
        for t, y, p in zip(texts, labels, preds) if p.label != y
    ]
    return {
        "n": len(labels),
        "holdout_accuracy": round(accuracy_score(labels, y_pred), 4),
        "holdout_accuracy_ci95": wilson_interval(sum(a == b for a, b in zip(y_pred, labels)), len(labels)),
        "holdout_macro_f1": round(f1_score(labels, y_pred, average="macro"), 4),
        "holdout_min_class_recall": round(min(report[c]["recall"] for c in LABELS), 4),
        "per_class": {c: {k: round(report[c][k], 3) for k in ("precision", "recall", "f1-score")}
                      for c in LABELS},
        "confusion_matrix": {"labels": list(LABELS), "matrix": cm.tolist()},
        "escalation_threshold": threshold,
        "auto_routed_coverage": round(coverage, 4),
        "auto_routed_accuracy": round(auto_acc, 4),
        "auto_routed_accuracy_ci95": wilson_interval(sum(a == b for a, b in confident), len(confident)),
        "threshold_curve": curve,
        "errors": errors,
    }


def check_gates(metrics: dict) -> list[str]:
    failures = []
    for name, (direction, bound) in PROMOTION_GATES.items():
        value = metrics.get(name)
        if value is None:
            failures.append(f"{name}: missing")
        elif (direction == "min" and value < bound) or (direction == "max" and value > bound):
            failures.append(f"{name}={value} violates {direction} {bound}")
    return failures


def write_report(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2))
