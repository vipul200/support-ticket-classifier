"""FastAPI service: POST /classify, GET /health.

Run: PYTHONPATH=src uvicorn ticket_classifier.api:app --reload
"""

from __future__ import annotations

import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from ticket_classifier import __version__, llm
from ticket_classifier.config import get_settings
from ticket_classifier.hybrid import HybridClassifier
from ticket_classifier.model import load

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("ticket_classifier.api")
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        pipe, meta = load(get_settings().artifacts_dir)
        state["classifier"] = HybridClassifier(pipe, meta)
        state["meta"] = meta
    except (FileNotFoundError, ValueError) as exc:
        log.warning("Classifier not loaded: %s", exc)
    yield
    state.clear()


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """If AIP_API_KEY is set, /classify needs a matching X-API-Key header.

    Production: put the service behind the API gateway (OAuth + per-client rate limits)
    so nobody can run up LLM cost anonymously.
    """
    expected = os.getenv("AIP_API_KEY")
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(401, "Invalid or missing X-API-Key")


app = FastAPI(title="Support Ticket Classifier", version=__version__, lifespan=lifespan)


class ClassifyRequest(BaseModel):
    text: str = Field(..., max_length=20000, description="Raw support message (subject + body).",
                      examples=["I was charged twice this month, please refund one"])


class ClassifyResponse(BaseModel):
    label: Literal["billing", "technical_issue", "account_access", "general_inquiry"]
    confidence: float = Field(..., ge=0, le=1, description="Confidence of the final decision.")
    source: Literal["ml", "llm", "rule"] = Field(..., description="Which tier made the decision.")
    needs_human_review: bool = Field(..., description="True: route to the human review queue.")
    model_version: str = Field(..., description="ML artifact version, plus '+<llm model>' if Claude decided.")
    ml_label: str | None = Field(None, description="The ML model's label (for audit / disagreement).")
    ml_confidence: float | None = Field(None, ge=0, le=1)
    reason: str | None = Field(None, description="LLM rationale or fallback reason.")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    classifier_loaded: bool
    model_version: str | None
    llm_enabled: bool
    llm_model: str


@app.get("/health", response_model=HealthResponse)
def health() -> dict:
    return {
        "status": "ok",
        "classifier_loaded": "classifier" in state,
        "model_version": state.get("meta", {}).get("model_version"),
        "llm_enabled": llm.llm_enabled(),
        "llm_model": get_settings().model,
    }


@app.post(
    "/classify",
    response_model=ClassifyResponse,
    dependencies=[Depends(require_api_key)],
    responses={401: {"description": "Missing/invalid X-API-Key (only when AIP_API_KEY is set)"},
               503: {"description": "Model not trained / failed integrity check"}},
)
def classify(req: ClassifyRequest) -> dict:
    clf: HybridClassifier | None = state.get("classifier")
    if clf is None:
        raise HTTPException(503, "Classifier not trained. Run `python -m ticket_classifier.cli train`.")
    start = time.perf_counter()
    result = clf.classify(req.text).to_dict()
    # Log the decision, never the raw text (PII).
    log.info("classify label=%s conf=%.2f source=%s review=%s ms=%.1f", result["label"],
             result["confidence"], result["source"], result["needs_human_review"],
             (time.perf_counter() - start) * 1000)
    return result
