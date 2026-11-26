"""Baseline model: TF-IDF (word + char n-grams) -> calibrated Logistic Regression.

Why this baseline: cheap, fast (<1 ms/ticket on CPU), explainable via feature
weights, robust to typos thanks to char n-grams, and gives calibrated
probabilities we can threshold for LLM escalation / human review.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from ticket_classifier import LABELS
from ticket_classifier.preprocess import clean_text

MODEL_FILE = "ticket_classifier.joblib"
META_FILE = "ticket_classifier.meta.json"


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]


def load_csv(path: Path) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["label"] not in LABELS:
                raise ValueError(f"Unknown label {row['label']!r} in {path}")
            if row["text"].strip():
                texts.append(row["text"])
                labels.append(row["label"])
    return texts, labels


def build_pipeline(seed: int = 42) -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )
    clf = CalibratedClassifierCV(
        LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", random_state=seed),
        cv=5,
        method="sigmoid",
    )
    return Pipeline([("features", features), ("clf", clf)])


def train(texts: list[str], labels: list[str], seed: int = 42) -> Pipeline:
    pipe = build_pipeline(seed)
    pipe.fit([clean_text(t) for t in texts], labels)
    return pipe


def predict(pipe: Pipeline, text: str) -> Prediction:
    probs = pipe.predict_proba([clean_text(text)])[0]
    classes = list(pipe.classes_)
    best = int(probs.argmax())
    return Prediction(
        label=classes[best],
        confidence=float(probs[best]),
        probabilities={c: round(float(p), 4) for c, p in zip(classes, probs)},
    )


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def save(pipe: Pipeline, artifacts_dir: Path, train_path: Path, metrics: dict) -> Path:
    """Persist the model with metadata so every prediction is traceable."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / MODEL_FILE
    joblib.dump(pipe, model_path)
    meta = {
        "model_version": f"tfidf-lr-{_file_sha(model_path)}",
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "train_data": str(train_path.name),
        "train_data_sha": _file_sha(train_path),
        "labels": list(pipe.classes_),
        "metrics": metrics,
    }
    (artifacts_dir / META_FILE).write_text(json.dumps(meta, indent=2))
    return model_path


def load(artifacts_dir: Path) -> tuple[Pipeline, dict]:
    # joblib uses pickle: only load artifacts produced by this repo's training job.
    model_path = artifacts_dir / MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(f"No model at {model_path}; run `python -m ticket_classifier.cli train`")
    meta = json.loads((artifacts_dir / META_FILE).read_text())
    actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if actual != meta.get("model_sha256"):
        raise ValueError(f"Model artifact hash mismatch for {model_path}; refusing to load")
    return joblib.load(model_path), meta
