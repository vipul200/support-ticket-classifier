import pytest
from fastapi.testclient import TestClient

from tests.conftest import DATA
from ticket_classifier.api import app
from ticket_classifier.model import save


@pytest.fixture
def client(pipe, tmp_path, monkeypatch):
    save(pipe, tmp_path, DATA / "tickets.csv", {})
    monkeypatch.setenv("AIP_ARTIFACTS_DIR", str(tmp_path))
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["classifier_loaded"] and body["llm_enabled"] is False


def test_classify_endpoint(client):
    body = client.post("/classify", json={"text": "I was charged twice this month"}).json()
    assert body["label"] == "billing" and "needs_human_review" in body


def test_api_key_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("AIP_API_KEY", "s3cret")
    assert client.post("/classify", json={"text": "refund"}).status_code == 401
    ok = client.post("/classify", json={"text": "refund"}, headers={"X-API-Key": "s3cret"})
    assert ok.status_code == 200


def test_503_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("AIP_ARTIFACTS_DIR", str(tmp_path))
    with TestClient(app) as c:
        assert c.post("/classify", json={"text": "x"}).status_code == 503
