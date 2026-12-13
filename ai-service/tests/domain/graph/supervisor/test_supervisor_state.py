"""Keyed reducers for supervisor audit / routing accumulators."""

from __future__ import annotations

from app.domain.graph.supervisor.state import (
    merge_agent_contributions,
    merge_routing_history,
)


def test_merge_agent_contributions_dedupes_by_digest():
    existing = [
        {"agent": "budget_searcher", "tool": "search_budgets", "args_digest": "aaa", "n": 1},
    ]
    new = [
        {"agent": "budget_searcher", "tool": "search_budgets", "args_digest": "aaa", "n": 2},
        {"agent": "budget_searcher", "tool": "search_budgets", "args_digest": "bbb", "n": 3},
    ]
    merged = merge_agent_contributions(existing, new)
    by_digest = {row["args_digest"]: row for row in merged}
    assert set(by_digest) == {"aaa", "bbb"}
    assert by_digest["aaa"]["n"] == 2  # last-write-wins


def test_merge_routing_history_idempotent_on_same_step():
    existing = [{"step": 1, "next_agent": "requirements_extractor"}]
    new = [
        {"step": 1, "next_agent": "requirements_extractor"},  # resume re-entry
        {"step": 2, "next_agent": "budget_searcher"},
    ]
    merged = merge_routing_history(existing, new)
    assert [r["step"] for r in merged] == [1, 2]
    assert len(merged) == 2
