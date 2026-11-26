"""Configuration, read from environment variables at call time."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    model: str
    offline: bool
    data_dir: Path
    artifacts_dir: Path
    # Below this ML confidence the ticket is escalated to the LLM.
    llm_escalation_threshold: float
    # Below this final (LLM) confidence the ticket goes to a human queue.
    human_review_threshold: float


def get_settings() -> Settings:
    return Settings(
        model=os.getenv("CLAUDE_MODEL", "claude-opus-5-5"),
        offline=os.getenv("AIP_OFFLINE", "0") == "1",
        data_dir=Path(os.getenv("AIP_DATA_DIR", PROJECT_ROOT / "data")),
        artifacts_dir=Path(os.getenv("AIP_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")),
        llm_escalation_threshold=float(os.getenv("AIP_LLM_THRESHOLD", "0.80")),
        human_review_threshold=float(os.getenv("AIP_HUMAN_THRESHOLD", "0.50")),
    )
