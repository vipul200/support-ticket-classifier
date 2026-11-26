# Scenario 1 — Customer-Support Message Classification

**Goal:** route every incoming support message to the right queue (`billing`, `technical_issue`,
`account_access`, `general_inquiry`) quickly, cheaply and safely, and send uncertain cases to a human.

## 1. Data I would need

| Data | Why | Source |
|---|---|---|
| Historical tickets: subject + body + channel (email/chat/form) | Training input | Helpdesk export (Zendesk / Freshdesk / ServiceNow) |
| **Final** category assigned by the resolving agent (not the first guess) | Label | Ticket audit log |
| Re-route events (ticket moved between queues) | Label noise signal, hard examples | Ticket audit log |
| Timestamps, language, customer tier, product area | Time-based split, slicing, fairness checks | CRM / ticket metadata |
| A **gold set** of ~300–500 tickets labelled by 2 annotators | Trustworthy test set, inter-annotator agreement (Cohen's κ) | Labelling sprint |
| A written label taxonomy with edge-case rules | Consistent labels for both humans and the LLM prompt | Support leads |

Volume target: ~1–2k labelled tickets per class is plenty for the ML baseline; the LLM path needs none.

> In this repo: `scripts/generate_tickets.py` creates 480 synthetic training tickets from templates,
> and `data/tickets_holdout.csv` holds 35 **hand-written** tickets with different wording, including
> mixed-intent ones. Only the holdout is used for reported metrics.

## 2. Preprocessing

Implemented in `src/ticket_classifier/preprocess.py`. **The same function runs at training and at serving time**, so the two can't drift apart.

1. Unicode NFKC normalisation and whitespace collapsing.
2. **PII masking** of emails, card numbers, phone numbers and URLs into `<EMAIL>`, `<CARD>` and similar tokens. This happens before
   anything reaches the model, the LLM or the logs (a GDPR and PCI requirement).
3. Strip sign-offs ("Regards, Sam"), quoted reply chains and signatures (production: email-thread parser).
4. Lower-casing for the TF-IDF model. The LLM receives the masked text with its original case.
5. Dataset hygiene (production): de-duplicate near-identical tickets, drop auto-replies and spam,
   detect the language, and resolve conflicting labels with the re-route history.
6. **Time-based split** (train on older months, test on the most recent). A random split leaks
   recurring incidents ("outage on 3 March") into the test set.

## 3. Model choice: a hybrid cascade

```
message ─► clean + mask PII ─► TF-IDF(word 1-2g + char 3-5g) ─► calibrated LogisticRegression
                                        │
                    confidence ≥ 0.80 ──┴── < 0.80
                          │                    │
                    return ML label      Claude (structured output, JSON schema = enum of labels)
                    (~30-70% traffic)          │
                                       confidence < 0.5 or disagrees with ML
                                               │
                                        needs_human_review = true
```

**Why a cascade instead of one model:**

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| TF-IDF + Logistic Regression | <1 ms, free, explainable, calibrated probabilities, robust to typos (char n-grams) | Misses the vocabulary long tail ("receipts", "SAML audience mismatch") | **Tier 1**: handles the easy, high-volume traffic |
| Fine-tuned transformer (DistilBERT / DeBERTa) | Better generalisation | Needs GPUs and thousands of labels, MLOps overhead | The upgrade path once more than 10k labels exist |
| LLM zero-shot (Claude) | No training data, understands intent and mixed messages, explains its decision | Cost and latency per call, needs guardrails | **Tier 2**: only for the uncertain share |
| LLM only | Simplest | Pays LLM cost for "I was charged twice" | Rejected |

Claude is called through `client.messages.parse()` with a Pydantic schema whose `category` is a
`Literal[...]`, so **the output is always one valid label**. Free-text parsing is never needed.
The prompt holds the taxonomy, rules for edge cases (for example, an API 401 counts as `technical_issue`),
a priority rule for mixed intents, and treats the ticket as untrusted data inside `<message>` tags,
which defends against prompt injection.

## 4. What the actual solution looks like

```
Helpdesk webhook ─► /classify (FastAPI) ─► HybridClassifier ─► route to queue
                                              │                   │
                                     prediction log           human-review queue
                                 (label, confidence, source,  (low confidence /
                                  model_version, no raw text)  disagreement)
                                              │
                         agent re-routes = feedback labels ─► weekly retrain ─► promotion gate
```

* `POST /classify` returns `{label, confidence, source: ml|llm|rule, needs_human_review, model_version, reason}`.
* **Model artifact** = joblib pipeline (preprocessing + model) plus `meta.json` (version hash,
  training-data hash, gate metrics). Every prediction can be traced to an exact model and dataset.
* **Graceful degradation:** if Claude is down or rate-limited, the API returns the ML label with
  `needs_human_review=true` instead of failing.
* Scaling: the ML tier is stateless and scales horizontally. LLM calls are bounded by the escalation rate;
  backfills use the Message Batches API (50% cheaper).

## 5. Evaluation approach

**Offline** (`python -m ticket_classifier.cli train` / `eval-hybrid`):
* Macro-F1 and per-class precision/recall (class imbalance makes accuracy misleading), plus the **confusion matrix**.
* **Coverage vs. accuracy curve** over confidence thresholds, used to pick the escalation threshold.
* **Promotion gates** declared up front, failing closed (the model is not saved if any gate fails):
  auto-routed accuracy ≥ 0.90, auto-routed coverage ≥ 0.25, macro-F1 ≥ 0.60.
* Error analysis: every misclassification is written to `artifacts/classifier_eval.json`.
* Slices (production): by language, channel, customer tier and ticket length.

**Results on the 35-ticket hand-written holdout:**

| Mode | Accuracy | Notes |
|---|---|---|
| ML only, all tickets | 68.6% (macro-F1 0.68) | Synthetic training templates don't cover the holdout vocabulary |
| ML auto-routed (conf ≥ 0.80) | **100%** on 31% of traffic | The gate passed |
| **Hybrid (ML + Claude)** | **35/35** | 24 escalated to Claude, all correct; 4 flagged for human review |
| Degraded (no LLM) | 68.6%, with 24/35 sent to humans | Fails safe |

> Caveat: n=35 is tiny, so this shows the method works, not production accuracy. The real
> plan is a ≥300-ticket gold set, time-split, with confidence intervals.

**Online:** shadow mode first (predict but don't route, then compare with the agents' choices). After that, a canary on
10% of queues. Ongoing metrics are the **re-route rate** (the main business KPI), the human-review rate, the LLM escalation
rate, the cost per ticket, and p95 latency.

## 6. Risks and issues

| Risk | Mitigation |
|---|---|
| Noisy or inconsistent historical labels | Use the final label, a gold set with κ, and re-route history; taxonomy doc |
| Multi-intent tickets ("charged twice AND can't log in") | Priority rule in the prompt, lower confidence, human review. Future work: multi-label output |
| Concept drift (new product, outage spike) | Monitor the label distribution and confidence histogram; weekly retrain; alert when the escalation rate jumps |
| PII leakage to the LLM or logs | Mask before inference; log decisions, not raw text; enterprise zero-retention terms |
| Prompt injection inside a ticket | Message wrapped as untrusted data; output constrained to an enum by structured output |
| LLM cost/latency spikes | ML handles the easy traffic; threshold tunable via `AIP_LLM_THRESHOLD`; batch API for backfills |
| LLM outage | Fallback to the ML label with human review (tested) |
| Over-confident ML model | Calibrated probabilities (`CalibratedClassifierCV`) plus a disagreement check |
| Class imbalance (billing dominates) | `class_weight="balanced"`, macro-F1, per-class recall gate |
| Unsafe model deserialisation (pickle) | Only load artifacts built by our CI; production would sign them or use skops/ONNX |
