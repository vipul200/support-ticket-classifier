from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from ticket_classifier import llm
from ticket_classifier.model import load_csv, train

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Isolate tests from the developer's shell: clear all AIP_* settings so defaults apply,
    and never hit the network unless a test opts in with `fake_llm`."""
    import os
    for key in [k for k in os.environ if k.startswith("AIP_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("AIP_OFFLINE", "1")
    llm.get_client.cache_clear()


@pytest.fixture(scope="session")
def pipe():
    return train(*load_csv(DATA / "tickets.csv"))


@pytest.fixture
def fake_llm(monkeypatch):
    """Enable the LLM path with a stub client; set `parse_result` / `raise_exc` per test."""
    stub = SimpleNamespace(calls=[], parse_result=None, raise_exc=None)

    def parse(**kwargs):
        stub.calls.append(kwargs)
        if stub.raise_exc:
            raise stub.raise_exc
        return stub.parse_result

    client = SimpleNamespace(messages=SimpleNamespace(parse=parse))
    monkeypatch.setenv("AIP_OFFLINE", "0")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(llm, "get_client", lambda: client)
    return stub
