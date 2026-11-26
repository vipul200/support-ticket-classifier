# Support Ticket Classifier

Automatically routes customer-support messages to the right team (**billing**, **technical issue**,
**account access**, **general inquiry**). A cheap ML model handles the easy majority, Claude handles
the hard long tail, and humans review only what the system is unsure about.

> AI Platform Engineer assessment — Scenario 1.
> * [docs/SPEC.md](docs/SPEC.md): **specification** (numbered requirements, API contract, decision rules, data contracts, requirement → test traceability)
> * [docs/DESIGN.md](docs/DESIGN.md): design rationale (data needed, preprocessing, model choice, evaluation, risks)
> * [docs/openapi.json](docs/openapi.json): machine-readable API contract

---

## 1. Business context

### The problem
Every support message has to be read by someone and sent to the right queue before work can start.
Manual triage is slow (customers wait), costs money (agents spend time sorting instead of solving), and
gets messages wrong. A mis-routed ticket bounces between teams, which doubles handling time and
hurts customer satisfaction.

### Who cares, and what they want

| Stakeholder | What they care about | How this system serves it |
|---|---|---|
| Customers | Fast first response | Ticket hits the right queue in seconds, 24/7 |
| Support agents | Less sorting, fewer bounced tickets | Auto-routing plus a short human-review queue for unclear cases |
| Support lead / Ops | Re-route rate, SLA compliance, staffing | Every decision is logged with confidence and source, ready for dashboards |
| Finance | Cost per ticket | LLM is used only where it adds value (~2/3 of tickets on this data, falling as the ML model learns) |
| Security / Compliance | No customer PII leaking to third parties or logs | PII is masked before the model, the LLM and the logs |

### Business KPIs this should move

| KPI | Definition | Target direction |
|---|---|---|
| **Re-route rate** | % of tickets moved to another queue after auto-routing | ↓ (the main quality KPI) |
| Time-to-first-touch | Message received → agent opens it | ↓ |
| Auto-routing rate | % of tickets routed without a human | ↑ |
| Human-review rate | % flagged `needs_human_review` | Low but not zero (zero means over-confidence) |
| Cost per ticket | Model + LLM spend ÷ tickets | Stays well below the cost of manual triage |

### Cost model (illustrative assumptions, not measured)
* ML tier: effectively free (<1 ms CPU per ticket).
* Claude tier (`claude-opus-5-5`, $4/$20 per million input/output tokens): about **1 cent per escalated ticket** (estimate).
* Manual triage at ~1 minute per ticket costs far more per ticket than either tier. The design choice
  that matters is **not** paying LLM prices for "I was charged twice", which is why the ML model goes first.

---

## 2. High-level architecture

```mermaid
flowchart LR
    subgraph Channels
        E[Email] & C[Chat] & F[Web form]
    end
    Channels --> HD[Helpdesk<br/>Zendesk / Freshdesk]
    HD -- webhook --> API["/classify API<br/>(FastAPI)"]

    subgraph Classifier["Hybrid classifier"]
        direction TB
        P[Clean text +<br/>mask PII] --> ML[TF-IDF + calibrated<br/>Logistic Regression]
        ML -->|confidence ≥ 0.80| OUT[Label]
        ML -->|confidence < 0.80| LLM[Claude<br/>structured output<br/>enum of 4 labels]
        LLM --> CHK{LLM confident<br/>and agrees?}
        CHK -->|yes| OUT
        CHK -->|no| HR[Label +<br/>needs_human_review]
        LLM -.->|LLM down / refusal| HR
    end
    API --> P
    OUT --> Q[Team queues:<br/>Billing · Tech · Access · General]
    HR --> HQ[Human review queue]
    HQ -- corrected label --> Q

    API -. decision log<br/>no raw text .-> LOG[(Prediction log)]
    Q -. re-route events .-> FB[(Feedback labels)]
    FB --> TR[Retrain job] --> GATE{Promotion<br/>gates} -->|pass| ART[(Versioned model<br/>artifact + hash)]
    ART --> ML
```

**Request path in words:** the helpdesk calls `/classify` → text is cleaned and PII-masked → the ML model
predicts → if confident, done; if not, Claude decides using a strict label schema → if Claude is
unsure or disagrees with ML, the ticket is labelled **and** flagged for a human. If Claude is
unavailable, the ML label is used with human review, so the API never fails.

**Learning loop:** when agents move tickets between queues, those moves become new training labels. A
retrain job builds a candidate model, and the model is **only promoted if it passes the evaluation gates**.

### Code map

```
src/ticket_classifier/
├── preprocess.py   clean_text(), mask_pii() (Luhn-checked cards, SSN, phone, email, URL)
├── model.py        TF-IDF (word + char n-grams) → calibrated LR; save/load with SHA-256 integrity check
├── hybrid.py       ML → Claude → human-review routing; prompt; structured-output schema
├── evaluate.py     metrics, confusion matrix, threshold curve, Wilson CIs, promotion gates
├── llm.py          Anthropic client, retries, error mapping, offline switch
├── config.py       all settings from environment variables
├── api.py          FastAPI: POST /classify, GET /health, optional API key
└── cli.py          train · classify · eval-hybrid
scripts/generate_tickets.py   deterministic synthetic training data
scripts/export_openapi.py     regenerate docs/openapi.json (API contract)
docs/SPEC.md                  specification: requirements, API contract, traceability
data/tickets_holdout.csv      35 hand-written test tickets (different wording, mixed intents)
```

---

## 3. The plan behind it

The work followed the ECC `mle-workflow` skill: **start from the business decision, not the model.**

1. **Define the decision and the cost of mistakes.** The decision is *which queue gets the ticket*.
   A wrong queue costs a bounce. "I'm not sure" costs a few seconds of human time. So the system should
   prefer flagging over guessing.
2. **Build the cheapest baseline that could work.** TF-IDF + Logistic Regression: fast, explainable,
   calibrated probabilities.
3. **Measure it on data it has never seen.** The training set comes from templates; the holdout was hand-written with
   different wording, so the test is honest.
4. **Let the error analysis pick the next step.** The baseline got 68.6%. Its errors were vocabulary gaps ("receipts",
   "SAML audience mismatch", "student discount"), which is exactly what an LLM is good at. So the next step
   was **escalating low-confidence tickets** to Claude, not a bigger ML model.
5. **Choose the threshold from the data.** The confidence/coverage curve showed that above 0.80 the ML model was
   100% right on 31% of tickets. Below that line, tickets escalate.
6. **Declare promotion gates before training and make them fail closed.** The first gates failed and the
   model was not saved; the gate worked. The gates were then reframed for the hybrid design: the ML model's job
   is to be *precise on what it keeps*, not right on everything.
7. **Harden.** PII masking, prompt-injection defence, outage fallback, artifact integrity check, API auth.
8. **Independent review.** The ECC `python-reviewer` and `rag-pipeline-reviewer` agents reviewed the code;
   every confirmed finding was fixed and covered by a regression test.

### Key design decisions

| Decision | Why | Alternative rejected |
|---|---|---|
| ML first, LLM second | Pays LLM cost only for hard tickets | LLM-only (expensive at volume); ML-only (68.6% on new wording) |
| Word **and** character n-grams | Character n-grams survive typos ("pasword", "invoce") | Word-only features |
| Calibrated probabilities | The 0.80 threshold only means something if the confidence is honest | Raw LR scores |
| Claude structured output with a `Literal` enum | Output is *always* one valid label, so no parsing failures | Free-text answer + regex |
| ML/LLM disagreement → human review | Two independent signals disagreeing is a strong risk signal | Trust the LLM blindly |
| Fail-safe fallback | An LLM outage must not stop ticket intake | Return HTTP 500 |
| Same preprocessing function for training and serving | Prevents train/serve skew | Separate notebook preprocessing |

---

## 4. How it was built (tech stack)

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python 3.12 | |
| ML | scikit-learn: `TfidfVectorizer`, `LogisticRegression`, `CalibratedClassifierCV`, `FeatureUnion` | Baseline classifier |
| LLM | Anthropic Python SDK, `claude-opus-5-5`, `messages.parse()` + Pydantic schema | Hard-case classification |
| API | FastAPI + Uvicorn, Pydantic request validation | Serving |
| Artifacts | joblib + JSON metadata (version, data hash, metrics, SHA-256) | Reproducible, traceable models |
| Testing | pytest, FastAPI `TestClient`, `monkeypatch`, stubbed LLM client | Offline test suite |
| Dev tooling | Claude Code + ECC plugin (`mle-workflow` skill, `python-reviewer` and `rag-pipeline-reviewer` agents) | Planning and code review |

---

## 5. Testing techniques

The suite has 25 automated tests and runs fully offline in about 8 seconds. Live evaluation against Claude is separate.

| Technique | What it covers | Where |
|---|---|---|
| **Unit tests** | PII masking, text cleaning, prediction output shape, probabilities summing to 1 | `test_preprocess.py`, `test_classifier.py` |
| **Determinism test** | Same input → same output (reproducibility) | `test_predict_is_deterministic` |
| **Mocking / test doubles** | The Claude client is replaced by a stub, so the LLM path is tested with no network or cost | `conftest.py::fake_llm` |
| **Fault injection** | Simulated `APIConnectionError` and model refusal → falls back to ML + human review | `test_llm_failure_*`, `test_llm_refusal_falls_back` |
| **LLM-input contract tests** | What is sent to the LLM: PII removed, ticket wrapped in `<message>` tags | `test_pii_never_sent_to_llm`, `test_low_confidence_escalates_to_llm` |
| **Edge cases** | Empty messages, ML/LLM disagreement | `test_empty_message_goes_to_human`, `test_disagreement_*` |
| **API / integration tests** | Real FastAPI app in-process: `/health`, `/classify`, 503 without a model, API-key auth | `test_api.py` |
| **Security regression tests** | Luhn card check, SSN, prompt-tag breakout, tampered model file refused | `test_security.py` |
| **Promotion gates (ML quality tests)** | Training fails closed if accuracy, coverage or macro-F1 fall below thresholds | `evaluate.py::PROMOTION_GATES` |
| **Holdout evaluation** | Hand-written tickets never seen in training; confusion matrix, per-class precision/recall | `cli.py train` |
| **Threshold analysis** | Coverage vs. accuracy at each confidence level | `threshold_curve` in the eval report |
| **Statistical honesty** | 95% Wilson confidence intervals on every reported rate | `evaluate.py::wilson_interval` |
| **End-to-end live eval** | Full ML + Claude path on the holdout | `cli.py eval-hybrid` |
| **Contract test** | Committed `docs/openapi.json` must match the API generated from code | `test_contract.py` |
| **Spec-traceability tests** | One test per spec requirement that lacked coverage; IDs in the test names | `test_spec.py` |
| **AI-assisted code review** | Independent agents looking for bugs and security issues; findings → regression tests | ECC agents |

### Results

| Mode | Accuracy on 35-ticket holdout |
|---|---|
| ML only, all tickets | 68.6% (macro-F1 0.68) |
| ML auto-routed (confidence ≥ 0.80) | 100% on 31% of tickets (95% CI 0.74–1.0) |
| **Hybrid ML + Claude** | **35/35 (95% CI 0.90–1.0)**; 24 escalated, 4 flagged for review |
| Degraded mode (no LLM) | 68.6%, with 24/35 safely sent to humans |

---

## 6. Run it on your local machine

### Prerequisites

| Tool | Version | Check with |
|---|---|---|
| Python | 3.11 or newer | `python3 --version` (Windows: `py --version`) |
| Git | any | `git --version` |
| Anthropic API key | optional | Without one, everything runs in offline mode (ML tier + human review) |

### Step 1: Get the code

```bash
git clone https://github.com/vipul200/support-ticket-classifier.git
cd support-ticket-classifier
```

### Step 2: Create a virtual environment and install dependencies

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

**Windows (PowerShell)**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "src"
```
> If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

You'll need to set `PYTHONPATH` again in every new terminal.

### Step 3: Add your Claude API key (optional)

**macOS / Linux**
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```
**Windows (PowerShell)**
```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```
No key? Set `AIP_OFFLINE=1` instead (`$env:AIP_OFFLINE = "1"` on Windows). Never commit your key;
`.env` is already in `.gitignore`, and `.env.example` lists every setting.

### Step 4: Run the tests

```bash
pytest -q
```
Expected output: `25 passed`. The tests are fully offline and never call Claude, whatever your settings are.

### Step 5: Train the model (required once, before anything else)

```bash
python scripts/generate_tickets.py         # creates data/tickets.csv (already included; safe to re-run)
python -m ticket_classifier.cli train
```
This prints holdout accuracy, the confusion matrix and the confidence-threshold curve, then the line
`gates passed; saved artifacts/ticket_classifier.joblib`. If a quality gate fails, the model is **not** saved.

### Step 6: Classify messages from the command line

```bash
python -m ticket_classifier.cli classify "I was charged twice and need a refund"
python -m ticket_classifier.cli classify "Our Okta SAML login fails with audience mismatch"
```
In the JSON output, `"source": "ml"` means the cheap model decided, `"llm"` means Claude decided,
and `"needs_human_review": true` means the ticket would go to a person.

| Try this message | Expected label |
|---|---|
| I was charged twice and need a refund | billing (decided by the ML model) |
| The dashboard shows a 500 error | technical_issue |
| I am not receiving the 2FA code | account_access |
| Do you offer an on-premise version? | general_inquiry (escalated to Claude) |
| I was billed twice AND now I can't log in | billing, with a reason explaining the mixed intent |

### Step 7: Run the full evaluation with Claude

```bash
python -m ticket_classifier.cli eval-hybrid
```
Expected (with an API key): `end-to-end accuracy: 35/35`.

### Step 8: Run it as a web service

```bash
uvicorn ticket_classifier.api:app --port 8000
```
Open **http://localhost:8000/docs** in a browser. Choose `POST /classify`, click **Try it out**, enter some text and
click **Execute**. You can also use curl from another terminal:

```bash
curl -s localhost:8000/health
curl -s localhost:8000/classify -H "content-type: application/json" \
     -d '{"text":"I cannot log in, the 2FA code never arrives"}'
```
On Windows PowerShell use `curl.exe`, or the browser page above.

### Step 9: Try the degraded mode (no LLM)

```bash
AIP_OFFLINE=1 python -m ticket_classifier.cli eval-hybrid     # Windows: $env:AIP_OFFLINE="1" first
```
Uncertain tickets are now flagged for human review instead of going to Claude. This is the fallback
used when Claude is down.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Claude credentials |
| `CLAUDE_MODEL` | `claude-opus-5-5` | LLM for escalations |
| `AIP_OFFLINE` | `0` | `1` disables LLM calls |
| `AIP_LLM_THRESHOLD` | `0.80` | ML confidence below which a ticket escalates |
| `AIP_HUMAN_THRESHOLD` | `0.50` | LLM confidence below which a ticket is flagged for review |
| `AIP_API_KEY` | — | If set, `/classify` requires an `X-API-Key` header |

### Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'ticket_classifier'` | Set `PYTHONPATH=src` in this terminal (step 2) and run from the repo root |
| `No model at artifacts/...` or `503 Classifier not trained` | Run step 5 (`train`) first |
| `Model artifact hash mismatch` | The model file was changed or corrupted. Re-run `train` |
| Output says `"reason": "llm unavailable"` | Check `ANTHROPIC_API_KEY` and your network; the system safely used the ML label |
| `401 Invalid or missing X-API-Key` | You set `AIP_API_KEY`; send the header `X-API-Key: <value>`, or unset it |
| `address already in use` | Another app is using the port; use `--port 8010` |
| `python3: command not found` (Windows) | Use `py` instead of `python3` |

## 7. Limitations and next steps

* **Small, synthetic data.** The holdout has 35 tickets and the threshold was chosen on it, so the numbers are optimistic.
  Next step: a ≥300-ticket gold set labelled by two people, split by time, with separate validation (threshold) and test (gates) sets.
* PII masking is regex-based (no names or addresses). Next step: Microsoft Presidio / NER.
* Single label only. Next step: multi-label output for mixed-intent tickets.
* Rollout plan: shadow mode (predict, don't route) → 10% canary → full, watching the re-route rate.
