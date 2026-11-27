"""API smoke tests (in-process). Set API_URL to run the same checks against a
running server or Docker container, e.g. API_URL=http://localhost:8000 pytest tests/test_api.py
"""

import os

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app

API_URL = os.environ.get("API_URL")


@pytest.fixture(scope="module")
def client():
    if API_URL:
        with httpx.Client(base_url=API_URL, timeout=60) as c:
            yield c
    else:
        with TestClient(app) as c:
            yield c


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True and body["corpus_groups"] > 9000


def test_search_returns_ranked_results_with_provenance(client):
    r = client.post("/search", json={"query": "We may terminate your account at any time.", "k": 5})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 5
    assert [h["rank"] for h in body["results"]] == [1, 2, 3, 4, 5]
    scores = [h["score"] for h in body["results"]]
    assert scores == sorted(scores, reverse=True)
    hit = body["results"][0]
    assert hit["method"] == body["method"]
    assert hit["occurrences"] and {"contract", "position", "original"} <= hit["occurrences"][0].keys()


def test_search_is_deterministic(client):
    payload = {"query": "governing law and jurisdiction", "k": 10}
    a = client.post("/search", json=payload).json()["results"]
    b = client.post("/search", json=payload).json()["results"]
    assert [h["group_id"] for h in a] == [h["group_id"] for h in b]


@pytest.mark.parametrize("payload", [
    {"query": "   ", "k": 5},
    {"query": "", "k": 5},
    {"k": 5},
    {"query": "valid", "k": 0},
    {"query": "valid", "k": 51},
    {"query": "valid", "k": "ten"},
    {"query": "valid", "k": 2.5},
    {"query": "x" * 2001, "k": 5},
])
def test_search_rejects_invalid_input(client, payload):
    assert client.post("/search", json=payload).status_code == 422


def test_classify(client):
    if not client.get("/ready").json()["classifier"]:
        assert client.post("/classify", json={"text": "anything"}).status_code == 503
        return
    r = client.post("/classify", json={"text": "We may terminate your account at any time without notice."})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["potentially_unfair"] == (body["probability"] >= body["threshold"])
    assert client.post("/classify", json={"text": " "}).status_code == 422


def test_ui_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "CLAIR" in r.text
