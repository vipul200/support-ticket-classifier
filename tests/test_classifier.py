from types import SimpleNamespace

import anthropic
import httpx

from ticket_classifier import LABELS
from ticket_classifier.evaluate import check_gates
from ticket_classifier.hybrid import HybridClassifier, LLMLabel
from ticket_classifier.model import predict

META = {"model_version": "test"}


def test_predict_returns_valid_label_and_probabilities(pipe):
    p = predict(pipe, "I was charged twice, please refund")
    assert p.label == "billing"
    assert set(p.probabilities) == set(LABELS)
    assert abs(sum(p.probabilities.values()) - 1) < 1e-3


def test_predict_is_deterministic(pipe):
    a = predict(pipe, "cannot log in, 2FA code never arrives")
    b = predict(pipe, "cannot log in, 2FA code never arrives")
    assert a == b


def test_empty_message_goes_to_human(pipe):
    r = HybridClassifier(pipe, META).classify("   ")
    assert r.needs_human_review and r.source == "rule"


def test_offline_low_confidence_flags_human_review(pipe):
    r = HybridClassifier(pipe, META).classify("question about stuff")
    assert r.source == "ml"
    assert r.needs_human_review is (r.confidence < 0.8)


def test_low_confidence_escalates_to_llm(pipe, fake_llm):
    fake_llm.parse_result = SimpleNamespace(
        stop_reason="end_turn",
        parsed_output=LLMLabel(category="general_inquiry", confidence=0.93, reason="pre-sales"),
    )
    r = HybridClassifier(pipe, META).classify("Do you offer an on-premise version?")
    assert r.source == "llm" and r.label == "general_inquiry"
    assert r.ml_label is not None
    # PII is masked and the message is wrapped as untrusted data
    sent = fake_llm.calls[0]["messages"][0]["content"]
    assert sent.startswith("<message>")


def test_pii_never_sent_to_llm(pipe, fake_llm):
    fake_llm.parse_result = SimpleNamespace(
        stop_reason="end_turn",
        parsed_output=LLMLabel(category="billing", confidence=0.9, reason="x"),
    )
    HybridClassifier(pipe, META).classify("hmm jane@corp.com 4111 1111 1111 1111 thing")
    assert fake_llm.calls, "expected low-confidence ticket to escalate"
    sent = fake_llm.calls[0]["messages"][0]["content"]
    assert "jane@corp.com" not in sent and "4111" not in sent


def test_llm_failure_falls_back_to_ml_with_review(pipe, fake_llm):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    fake_llm.raise_exc = anthropic.APIConnectionError(request=req)
    r = HybridClassifier(pipe, META).classify("Do you offer an on-premise version?")
    assert r.source == "ml" and r.needs_human_review and r.reason == "llm unavailable"


def test_llm_refusal_falls_back(pipe, fake_llm):
    fake_llm.parse_result = SimpleNamespace(stop_reason="refusal", parsed_output=None)
    r = HybridClassifier(pipe, META).classify("Do you offer an on-premise version?")
    assert r.source == "ml" and r.needs_human_review


def test_disagreement_with_ml_flags_review(pipe, fake_llm):
    fake_llm.parse_result = SimpleNamespace(
        stop_reason="end_turn",
        parsed_output=LLMLabel(category="technical_issue", confidence=0.6, reason="x"),
    )
    r = HybridClassifier(pipe, META).classify("Can you tell me if there's a student discount?")
    assert r.source == "llm" and r.ml_label != "technical_issue"
    assert r.needs_human_review


def test_promotion_gates_fail_closed():
    assert check_gates({}) != []
    good = {"auto_routed_accuracy": 0.95, "auto_routed_coverage": 0.4, "holdout_macro_f1": 0.7}
    assert check_gates(good) == []
    assert check_gates({**good, "auto_routed_accuracy": 0.5})
