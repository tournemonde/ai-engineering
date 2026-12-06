"""HTTP contract for ``/v1/estimate/supervisor`` (network-free)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from slowapi.errors import RateLimitExceeded

from app.api import security
from app.api.rate_limiting import limiter, rate_limit_exceeded_handler
from app.api.routers.estimate_supervisor import router
from app.domain.graph.supervisor.build import build_supervisor_graph
from tests.domain.graph.supervisor.conftest import (
    TRANSCRIPT,
    FakeWrapper,
    install_stub_backend,
)

EST_KEY = "test-estimate-key"


@pytest.fixture
def client(monkeypatch):
    install_stub_backend(monkeypatch, empty=True)
    wrapper = FakeWrapper()
    monkeypatch.setattr("app.dependencies.get_llm_wrapper", lambda: wrapper)
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: type("S", (), {"ESTIMATE_API_KEY": EST_KEY, "RETRIEVAL_API_KEY": "ret"})(),
    )

    app = FastAPI()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
    app.state.supervisor_graph = build_supervisor_graph(MemorySaver())
    app.include_router(router)

    with TestClient(app) as c:
        yield c


def _headers():
    return {"X-API-Key": EST_KEY}


def test_start_pauses_awaiting_human_review(client):
    resp = client.post(
        "/v1/estimate/supervisor",
        json={"transcript": TRANSCRIPT, "estimation_id": "api-1"},
        headers=_headers(),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "awaiting_human_review"
    assert body["pending_gate"] is not None
    assert body["pending_gate"]["gate"] == "human_review"
    assert body["estimate"] is not None


def test_resume_then_409_on_double_resume(client):
    start = client.post(
        "/v1/estimate/supervisor",
        json={"transcript": TRANSCRIPT, "estimation_id": "api-2"},
        headers=_headers(),
    )
    assert start.status_code == 200

    resumed = client.post(
        "/v1/estimate/supervisor/api-2/resume",
        json={"decision": {"action": "approve"}},
        headers=_headers(),
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["status"] == "validated"
    assert resumed.json()["human_decision"]["action"] == "approve"

    again = client.post(
        "/v1/estimate/supervisor/api-2/resume",
        json={"decision": {"action": "approve"}},
        headers=_headers(),
    )
    assert again.status_code == 409


def test_503_when_graph_missing(monkeypatch):
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: type("S", (), {"ESTIMATE_API_KEY": EST_KEY, "RETRIEVAL_API_KEY": "ret"})(),
    )

    app = FastAPI()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
    app.state.supervisor_graph = None
    app.include_router(router)

    with TestClient(app) as c:
        resp = c.post(
            "/v1/estimate/supervisor",
            json={"transcript": TRANSCRIPT, "estimation_id": "x"},
            headers=_headers(),
        )
    assert resp.status_code == 503
