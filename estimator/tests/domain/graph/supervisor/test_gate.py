"""HITL trigger conditions and interrupt resume."""

from __future__ import annotations

from app.domain.graph.supervisor.gate import review_reasons


def test_review_reasons_low_confidence(monkeypatch):
    monkeypatch.setattr(
        "app.domain.graph.supervisor.gate.get_settings",
        lambda: type(
            "S",
            (),
            {
                "SUPERVISOR_CONFIDENCE_THRESHOLD": 0.6,
                "SUPERVISOR_MIN_GROUNDED_RATIO": 0.5,
            },
        )(),
    )
    state = {
        "confidence": 0.2,
        "budget_matches": [],
        "validation": {"grounded_ratio": 0.0, "issues": ["x"]},
        "estimate": {"total_engineer_days": 10, "components": []},
    }
    reasons = review_reasons(state)  # type: ignore[arg-type]
    assert any(r.startswith("low_confidence") for r in reasons)
    assert "no_precedent" in reasons


def test_review_reasons_clean_when_healthy(monkeypatch):
    monkeypatch.setattr(
        "app.domain.graph.supervisor.gate.get_settings",
        lambda: type(
            "S",
            (),
            {
                "SUPERVISOR_CONFIDENCE_THRESHOLD": 0.6,
                "SUPERVISOR_MIN_GROUNDED_RATIO": 0.5,
            },
        )(),
    )
    state = {
        "confidence": 0.9,
        "budget_matches": [
            {"component": "API", "reference_budget_id": "b1", "amount": 40.0, "distance": 0.1}
        ],
        "validation": {"grounded_ratio": 1.0, "issues": []},
        "estimate": {
            "total_engineer_days": 5,
            "components": [{"name": "API", "engineer_days": 5}],
        },
    }
    assert review_reasons(state) == []  # type: ignore[arg-type]
