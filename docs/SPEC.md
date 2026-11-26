# Support Ticket Classifier — Specification

| | |
|---|---|
| Version | 1.0.0 |
| Status | Implemented (assessment prototype) |
| Related | [README](../README.md) (overview and how to run) · [DESIGN](DESIGN.md) (rationale and alternatives) · [openapi.json](openapi.json) (machine-readable API contract) |

This document states **what the system must do**, precisely enough to build, test and review it.
Every requirement has an ID, a check that decides pass or fail, and the test that verifies it (§10).
"MUST" is mandatory; "SHOULD" is a target that isn't enforced automatically.

---

## 1. Purpose and scope

**Purpose:** assign every incoming customer-support message to exactly one team queue, and flag messages
where an automatic decision is not trustworthy enough for human review.

| In scope | Out of scope (v1) |
|---|---|
| Single-label classification into 4 categories | Multi-label tickets, sentiment, priority/urgency |
| ML tier + LLM escalation + human-review flag | The human-review UI itself (it belongs to the helpdesk) |
| Synchronous HTTP API and CLI | Message queues, batch backfill jobs |
| Training, evaluation, promotion gates, versioned artifacts | Automated scheduled retraining, model registry |
| PII masking before inference and logging | Name/address detection (needs NER) |
| English text | Other languages |

## 2. Glossary

| Term | Meaning |
|---|---|
| **ML tier** | TF-IDF + calibrated logistic regression model (`model.py`) |
| **LLM tier** | Claude, called with a structured-output schema (`hybrid.py`) |
| **Escalation** | Sending a ticket from the ML tier to the LLM tier because ML confidence < `T_llm` |
| **Auto-routed** | Decided by the ML tier alone (confidence ≥ `T_llm`) |
| **Human review** | `needs_human_review = true`; the helpdesk puts the ticket in a review queue |
| **Degraded mode** | The LLM is disabled or unavailable; the system must still answer |
| **Promotion gate** | A metric threshold a newly trained model must meet before it is saved |
| `T_llm` | Escalation threshold, default **0.80** (`AIP_LLM_THRESHOLD`) |
| `T_human` | Minimum LLM confidence, default **0.50** (`AIP_HUMAN_THRESHOLD`) |
| `T_agree` | LLM confidence above which disagreement with ML is tolerated: **0.85** (constant) |

## 3. Label taxonomy

| Label | Definition | Edge-case rules |
|---|---|---|
| `billing` | Charges, invoices, refunds, payment methods, pricing of an existing subscription | Money taken incorrectly outranks other intents in a mixed message |
| `technical_issue` | Bugs, errors, crashes, performance, integration or API failures | **API 401 with a token counts as technical, not account access** |
| `account_access` | Login, passwords, 2FA, SSO, locked accounts, user/admin access, account deletion | SSO/SAML login failures count here |
| `general_inquiry` | Pre-sales, features, policies, compliance, feedback, anything else | Default for empty messages (always flagged for review) |

This table is the single source of truth; the LLM system prompt in `hybrid.py` encodes it word for word.

---

## 4. Functional requirements

### 4.1 Classification

| ID | Requirement | Acceptance check |
|---|---|---|
| **CLS-FR-01** | The system MUST return exactly one label from the taxonomy (§3) for every non-empty message. | Output `label` ∈ the 4 labels; the API schema enforces it as an enum |
| **CLS-FR-02** | The ML tier MUST return a probability for every label, summing to 1. | `abs(sum(p) − 1) < 1e-3` |
| **CLS-FR-03** | ML prediction MUST be deterministic for the same input and model. | Two calls give identical results |
| **CLS-FR-04** | If ML confidence ≥ `T_llm`, the system MUST return the ML label with `source="ml"` and `needs_human_review=false`, without calling the LLM. | No LLM call is recorded |
| **CLS-FR-05** | If ML confidence < `T_llm` and the LLM is enabled, the system MUST escalate to the LLM tier. | `source="llm"`, `ml_label` populated |
| **CLS-FR-06** | LLM output MUST be constrained by a JSON schema whose `category` is an enum of the 4 labels; free-text parsing is not allowed. | `messages.parse(output_format=LLMLabel)` |
| **CLS-FR-07** | On an LLM decision, `needs_human_review` MUST be true if (LLM label ≠ ML label **and** LLM confidence < `T_agree`) **or** LLM confidence < `T_human`. | Disagreement test |
| **CLS-FR-08** | An empty or whitespace-only message MUST return `general_inquiry`, `confidence=0`, `source="rule"`, `needs_human_review=true`. | Empty-message test |
| **CLS-FR-09** | Every response MUST include `model_version`. For LLM decisions it is `<ml-version>+<llm-model>`. | Response field present |

### 4.2 Degraded mode and failure handling

| ID | Requirement | Acceptance check |
|---|---|---|
| **CLS-FR-10** | If the LLM is disabled (`AIP_OFFLINE=1` or no credentials), the ML label MUST be returned, with `needs_human_review = (confidence < T_llm)`. | Offline test |
| **CLS-FR-11** | If the LLM call fails (network, rate limit, 5xx, auth), the system MUST return the ML label with `source="ml"`, `needs_human_review=true`, `reason="llm unavailable"`, and MUST NOT return an HTTP error. | Fault-injection test |
| **CLS-FR-12** | If the LLM refuses (`stop_reason="refusal"`) or returns no parsed output, the behaviour MUST be the same as CLS-FR-11. | Refusal test |
| **CLS-FR-13** | Programming errors (anything other than an Anthropic API error) MUST propagate rather than be silently degraded. | `except anthropic.APIError` only |

### 4.3 Preprocessing and LLM input

| ID | Requirement | Acceptance check |
|---|---|---|
| **CLS-FR-14** | The same `clean_text()` function MUST be used at training and serving time (no train/serve skew). | Single code path in `model.py` |
| **CLS-FR-15** | `clean_text` MUST apply NFKC normalisation, PII masking, sign-off removal, whitespace collapsing and lower-casing; `None` and empty input give `""`. | Preprocess tests |
| **CLS-FR-16** | Text sent to the LLM MUST be PII-masked and wrapped in `<message>` tags, and any `<message>`/`</message>` tags inside the text MUST be removed. | PII and tag-breakout tests |
| **CLS-FR-17** | Text sent to the LLM MUST be truncated to 4,000 characters, with an explicit "(Message truncated for length.)" note. | `MAX_CHARS` in `hybrid.py` |

### 4.4 Training, evaluation and artifacts

| ID | Requirement | Acceptance check |
|---|---|---|
| **CLS-FR-18** | Training MUST evaluate on the holdout set and produce: accuracy (with 95% Wilson CI), macro-F1, per-class precision/recall/F1, confusion matrix, threshold curve, auto-routed coverage and accuracy, and the list of misclassified tickets (PII-masked). | `artifacts/classifier_eval.json` |
| **CLS-FR-19** | A model MUST NOT be saved unless all promotion gates (§8) pass; failure exits with code 1. | Gate test; the CLI exit code |
| **CLS-FR-20** | A saved artifact MUST have a metadata file with `model_version`, `model_sha256`, `train_data`, `train_data_sha`, `labels` and the gate metrics. | `*.meta.json` |
| **CLS-FR-21** | Loading MUST verify the SHA-256 of the model file against the metadata and refuse a mismatch before unpickling. | Tampered-artifact test |
| **CLS-FR-22** | The training data loader MUST reject unknown labels and skip empty texts. | `load_csv` raises `ValueError` |

### 4.5 API

| ID | Requirement | Acceptance check |
|---|---|---|
| **CLS-FR-23** | `POST /classify` MUST accept and return the schemas in §6; invalid input gives HTTP 422. | API test, contract test |
| **CLS-FR-24** | If no valid model is loaded, `/classify` MUST return 503 and the service MUST still start. | 503 test |
| **CLS-FR-25** | If `AIP_API_KEY` is set, `/classify` MUST require a matching `X-API-Key` header (constant-time comparison), otherwise 401. | API-key test |
| **CLS-FR-26** | `GET /health` MUST report whether the model is loaded, the model version, whether the LLM is enabled, and the LLM model name. | Health test |
| **CLS-FR-27** | The committed `docs/openapi.json` MUST equal the schema generated from the running code. | Contract test |

---

## 5. Non-functional requirements

| ID | Category | Requirement | Status |
|---|---|---|---|
| **CLS-NFR-01** | Latency | ML tier p95 < 50 ms per ticket on one CPU | SHOULD (observed: a few ms) |
| **CLS-NFR-02** | Latency | LLM-escalated request p95 < 10 s | SHOULD (observed: ~3 s) |
| **CLS-NFR-03** | Availability | An LLM outage MUST NOT reduce API availability (CLS-FR-11) | MUST, tested |
| **CLS-NFR-04** | Privacy | Raw ticket text MUST NOT be written to application logs; logs contain label, confidence, source, review flag and latency only | MUST |
| **CLS-NFR-05** | Privacy | Emails, URLs, Luhn-valid card numbers, US SSNs and phone numbers MUST be masked before the model, the LLM and the eval reports | MUST, tested |
| **CLS-NFR-06** | Security | Ticket content is treated as untrusted data in the LLM prompt (CLS-FR-16) | MUST, tested |
| **CLS-NFR-07** | Security | Model artifacts are only loaded after an integrity check (CLS-FR-21) | MUST, tested |
| **CLS-NFR-08** | Cost | LLM calls only for tickets below `T_llm`; the escalation rate SHOULD be monitored and SHOULD fall as training data grows | SHOULD |
| **CLS-NFR-09** | Reproducibility | Training data generation is seeded (seed 42); the model uses fixed `random_state`; artifacts record data hashes | MUST |
| **CLS-NFR-10** | Testability | The full test suite MUST run offline, with no network or API key | MUST (all 25 tests) |
| **CLS-NFR-11** | Scalability | The service is stateless (model loaded at startup) and scales horizontally | SHOULD |

---

## 6. API contract

Machine-readable version: [openapi.json](openapi.json). Interactive docs: `http://localhost:8000/docs`.

### `POST /classify`

**Request**

| Field | Type | Rules |
|---|---|---|
| `text` | string | Required, max 20,000 characters |

**Response 200**

| Field | Type | Description |
|---|---|---|
| `label` | enum: `billing` \| `technical_issue` \| `account_access` \| `general_inquiry` | Final decision |
| `confidence` | float 0–1 | Confidence of the final decision |
| `source` | enum: `ml` \| `llm` \| `rule` | Which tier decided |
| `needs_human_review` | bool | Route to the human review queue |
| `model_version` | string | e.g. `tfidf-lr-635ca6b24e59` or `tfidf-lr-635ca6b24e59+claude-opus-5-5` |
| `ml_label` | string \| null | ML tier's label (audit / disagreement analysis) |
| `ml_confidence` | float \| null | ML tier's confidence |
| `reason` | string \| null | LLM rationale, `"llm unavailable"`, or `"empty message"` |

**Errors:** `401` invalid or missing API key (only when configured) · `422` invalid body · `503` model not loaded.

**Example**

```http
POST /classify
{"text": "Our Okta SAML login fails with audience mismatch"}

200 OK
{
  "label": "account_access", "confidence": 0.8, "source": "llm", "needs_human_review": false,
  "model_version": "tfidf-lr-635ca6b24e59+claude-opus-5-5",
  "ml_label": "account_access", "ml_confidence": 0.6153,
  "reason": "An Okta SAML SSO login failure falls under account access..."
}
```

### `GET /health`

Returns `{status: "ok", classifier_loaded, model_version, llm_enabled, llm_model}`.

---

## 7. Decision logic (normative)

```
classify(text):
    if text is empty/whitespace:
        return general_inquiry, conf=0, source=rule, review=true                 # CLS-FR-08
    ml = ML(clean_text(text))
    if ml.confidence >= T_llm:
        return ml.label, source=ml, review=false                                 # CLS-FR-04
    if LLM disabled:
        return ml.label, source=ml, review=true                                  # CLS-FR-10
    try:
        llm = Claude(neutralize_tags(mask_pii(text))[:4000])                     # CLS-FR-16/17
    except API error or refusal:
        return ml.label, source=ml, review=true, reason="llm unavailable"        # CLS-FR-11/12
    conf = clamp(llm.confidence, 0, 1)
    review = (llm.label != ml.label and conf < T_agree) or conf < T_human        # CLS-FR-07
    return llm.label, conf, source=llm, review
```

| ML conf ≥ 0.80 | LLM available | LLM result | Output source | Human review |
|---|---|---|---|---|
| yes | — | — | `ml` | no |
| no | no | — | `ml` | **yes** |
| no | yes | error / refusal | `ml` | **yes** |
| no | yes | conf < 0.50 | `llm` | **yes** |
| no | yes | disagrees with ML, conf < 0.85 | `llm` | **yes** |
| no | yes | otherwise | `llm` | no |

---

## 8. Data contracts and quality gates

### Training and holdout data (`data/*.csv`)

| Column | Type | Rules |
|---|---|---|
| `text` | string | UTF-8; empty rows are skipped |
| `label` | string | One of the 4 labels; anything else is an error |

* `tickets.csv`: 480 rows (120 per class), generated by `scripts/generate_tickets.py` (seed 42).
* `tickets_holdout.csv`: 35 hand-written rows, phrased differently and including mixed intents. It never overlaps with training data.

### Model artifact (`artifacts/`)

| File | Contents |
|---|---|
| `ticket_classifier.joblib` | sklearn pipeline (features + calibrated classifier) |
| `ticket_classifier.meta.json` | `model_version`, `model_sha256`, `train_data`, `train_data_sha`, `labels`, `metrics` |
| `classifier_eval.json` | Full evaluation report (CLS-FR-18) |

### Promotion gates (fail closed)

| Gate | Threshold | Rationale |
|---|---|---|
| `auto_routed_accuracy` | ≥ 0.90 | The ML tier must be precise on the tickets it keeps |
| `auto_routed_coverage` | ≥ 0.25 | Otherwise the ML tier saves too little LLM cost to be worth having |
| `holdout_macro_f1` | ≥ 0.60 | Minimum quality for degraded mode |

### Current verified results

| Metric | Value |
|---|---|
| ML auto-routed | 31% coverage, 100% accuracy (95% CI 0.74–1.0) |
| Hybrid end-to-end (live Claude) | 35/35 (95% CI 0.90–1.0); 4 flagged for review |
| Degraded mode | 68.6% accuracy; every uncertain ticket flagged |

---

## 9. Configuration

| Variable | Default | Affects |
|---|---|---|
| `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` | — | LLM enabled if either is set |
| `CLAUDE_MODEL` | `claude-opus-5-5` | LLM tier model |
| `AIP_OFFLINE` | `0` | `1` disables the LLM tier |
| `AIP_LLM_THRESHOLD` | `0.80` | `T_llm` |
| `AIP_HUMAN_THRESHOLD` | `0.50` | `T_human` |
| `AIP_DATA_DIR` | `data/` | Training/holdout location |
| `AIP_ARTIFACTS_DIR` | `artifacts/` | Model location |
| `AIP_API_KEY` | — | Enables the API-key check |

---

## 10. Traceability: requirements → tests

| Requirement | Verified by |
|---|---|
| CLS-FR-01, 02 | `test_classifier.py::test_predict_returns_valid_label_and_probabilities`, `test_contract.py` (enum in schema) |
| CLS-FR-03 | `test_classifier.py::test_predict_is_deterministic` |
| CLS-FR-04 | `test_spec.py::test_cls_fr_04_confident_ticket_never_calls_llm` |
| CLS-FR-10 | `test_classifier.py::test_offline_low_confidence_flags_human_review` |
| CLS-FR-05, 06 | `test_classifier.py::test_low_confidence_escalates_to_llm` |
| CLS-FR-07 | `test_classifier.py::test_disagreement_with_ml_flags_review` |
| CLS-FR-08 | `test_classifier.py::test_empty_message_goes_to_human` |
| CLS-FR-11 | `test_classifier.py::test_llm_failure_falls_back_to_ml_with_review` |
| CLS-FR-12 | `test_classifier.py::test_llm_refusal_falls_back` |
| CLS-FR-15 | `test_preprocess.py::test_clean_text_normalises_case_whitespace_and_signoff`, `test_clean_text_handles_none_and_empty` |
| CLS-FR-16, NFR-05 | `test_classifier.py::test_pii_never_sent_to_llm`, `test_preprocess.py::test_mask_pii_replaces_email_card_phone_url`, `test_security.py::test_card_masking_uses_luhn_and_keeps_order_numbers`, `test_security.py::test_ticket_cannot_break_out_of_message_tags` |
| CLS-FR-19 | `test_classifier.py::test_promotion_gates_fail_closed` |
| CLS-FR-21, NFR-07 | `test_security.py::test_tampered_model_artifact_is_refused` |
| CLS-FR-23 | `test_api.py::test_classify_endpoint` |
| CLS-FR-24 | `test_api.py::test_503_when_model_missing` |
| CLS-FR-25 | `test_api.py::test_api_key_required_when_configured` |
| CLS-FR-26 | `test_api.py::test_health` |
| CLS-FR-27 | `test_contract.py::test_openapi_spec_is_up_to_date` |
| CLS-FR-18, gates (§8) | Live: `python -m ticket_classifier.cli train` and `eval-hybrid` |
| CLS-FR-17 | `test_spec.py::test_cls_fr_17_long_message_truncated_for_llm` |
| CLS-FR-20 | `test_spec.py::test_cls_fr_20_artifact_metadata_has_required_fields` |
| CLS-FR-22 | `test_spec.py::test_cls_fr_22_loader_rejects_unknown_labels_and_skips_empty` |
| CLS-FR-13, 14 | Code review (structural: one `except anthropic.APIError`; one `clean_text` call site) |

---

## 11. Assumptions, constraints and open items

**Assumptions**
* The helpdesk sends subject + body as one text field, and owns the review queue UI.
* Historical agent-assigned labels (the final queue) are available as training data in production.

**Known gaps (backlog)**
* CLS-FR-13 and 14 are verified by code review only; a train/serve-equivalence test would make FR-14 automatic.
* Evaluation set too small (n=35), and the threshold was chosen on it. Next: a ≥300-ticket gold set,
  time-split into separate validation and test sets.
* Name/address PII detection (Presidio/NER); multi-label output; non-English input.
* Production rollout: shadow mode → 10% canary → full, with re-route-rate monitoring and a rollback to the previous artifact.
