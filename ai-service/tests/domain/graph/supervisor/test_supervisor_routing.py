"""Unit tests for digest / legality / fallback helpers."""

from __future__ import annotations

from app.domain.graph.supervisor.supervisor import (
    _fallback_next,
    _is_legal,
    build_state_digest,
)


def test_digest_is_compact():
    state = {
        "requirements": ["a", "b"],
        "components": [{"name": "API", "category": "backend"}],
        "budget_matches": [],
        "estimate": None,
        "validation": None,
        "routing_history": [],
    }
    digest = build_state_digest(state)  # type: ignore[arg-type]
    assert "requirements_extracted: 2" in digest
    assert "estimate_produced: False" in digest
    assert "transcript" not in digest.lower()


def test_fallback_ladder_order():
    empty: dict = {}
    assert _fallback_next(empty) == "requirements_extractor"  # type: ignore[arg-type]

    with_reqs = {
        "requirements": ["a"],
        "components": [{"name": "A", "category": "backend"}],
        "routing_history": [],
    }
    assert _fallback_next(with_reqs) == "budget_searcher"  # type: ignore[arg-type]

    searched = {
        **with_reqs,
        "routing_history": [{"step": 1, "next_agent": "budget_searcher"}],
    }
    assert _fallback_next(searched) == "estimate_generator"  # type: ignore[arg-type]

    estimated = {**searched, "estimate": {"components": []}}
    assert _fallback_next(estimated) == "coherence_validator"  # type: ignore[arg-type]

    validated = {**estimated, "validation": {"ok": True}}
    assert _fallback_next(validated) == "human_review_gate"  # type: ignore[arg-type]


def test_estimate_generator_legal_after_empty_search():
    """Completed (visited) search is enough — empty matches must not loop forever."""
    state = {
        "requirements": ["a"],
        "components": [{"name": "A", "category": "backend"}],
        "budget_matches": [],
        "estimate": None,
        "routing_history": [{"step": 2, "next_agent": "budget_searcher"}],
    }
    assert _is_legal(state, "estimate_generator")  # type: ignore[arg-type]
