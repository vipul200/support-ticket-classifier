"""Tests added to close gaps found while writing docs/SPEC.md (IDs refer to the spec)."""

import json
from types import SimpleNamespace

import pytest

from tests.conftest import DATA
from ticket_classifier.hybrid import MAX_CHARS, HybridClassifier, LLMLabel
from ticket_classifier.model import load_csv, save

META = {"model_version": "test"}


def test_cls_fr_04_confident_ticket_never_calls_llm(pipe, fake_llm):
    r = HybridClassifier(pipe, META).classify("I was charged twice, please refund one of them")
    assert r.source == "ml" and r.confidence >= 0.8 and not r.needs_human_review
    assert fake_llm.calls == []


def test_cls_fr_17_long_message_truncated_for_llm(pipe, fake_llm):
    fake_llm.parse_result = SimpleNamespace(
        stop_reason="end_turn",
        parsed_output=LLMLabel(category="general_inquiry", confidence=0.9, reason="x"),
    )
    HybridClassifier(pipe, META).classify("hmm " * 3000)
    sent = fake_llm.calls[0]["messages"][0]["content"]
    assert "(Message truncated for length.)" in sent
    assert len(sent) < MAX_CHARS + 100


def test_cls_fr_20_artifact_metadata_has_required_fields(pipe, tmp_path):
    save(pipe, tmp_path, DATA / "tickets.csv", {"m": 1})
    meta = json.loads((tmp_path / "ticket_classifier.meta.json").read_text())
    assert {"model_version", "model_sha256", "train_data", "train_data_sha", "labels", "metrics"} <= set(meta)


def test_cls_fr_22_loader_rejects_unknown_labels_and_skips_empty(tmp_path):
    good = tmp_path / "good.csv"
    good.write_text('text,label\n"refund please",billing\n"  ",billing\n')
    assert load_csv(good) == (["refund please"], ["billing"])
    bad = tmp_path / "bad.csv"
    bad.write_text("text,label\nhello,spam\n")
    with pytest.raises(ValueError, match="Unknown label"):
        load_csv(bad)
