"""Least-privilege guard around S12 dispatch_tool."""

from __future__ import annotations

import pytest

from app.domain.graph.supervisor.privilege import (
    AGENT_PRIVILEGES,
    PrivilegeViolation,
    guarded_dispatch,
)


@pytest.mark.asyncio
async def test_denied_tool_never_reaches_dispatch(monkeypatch):
    called = {"n": 0}

    async def boom(*args, **kwargs):
        called["n"] += 1
        raise AssertionError("dispatch_tool must not be called")

    monkeypatch.setattr(
        "app.domain.graph.supervisor.privilege.dispatch_tool", boom
    )
    monkeypatch.setattr(
        "app.domain.graph.supervisor.privilege.get_settings",
        lambda: type(
            "S",
            (),
            {
                "SUPERVISOR_PRIVILEGE_STRICT": False,
                "SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS": 200,
            },
        )(),
    )

    result = await guarded_dispatch(
        "requirements_extractor",
        "search_budgets",
        {"query": "x", "filters": None},
        backend=lambda q, s: None,  # type: ignore[arg-type, return-value]
        consensus_fn=lambda pairs: (0, 0.0, 0.0),
    )
    assert result["denied"] is True
    assert called["n"] == 0


@pytest.mark.asyncio
async def test_strict_mode_raises(monkeypatch):
    monkeypatch.setattr(
        "app.domain.graph.supervisor.privilege.get_settings",
        lambda: type(
            "S",
            (),
            {
                "SUPERVISOR_PRIVILEGE_STRICT": True,
                "SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS": 200,
            },
        )(),
    )
    with pytest.raises(PrivilegeViolation):
        await guarded_dispatch(
            "budget_searcher",
            "derive_task_hours",
            {"module": "m", "task": "t", "neighbors": []},
            backend=lambda q, s: None,  # type: ignore[arg-type, return-value]
            consensus_fn=lambda pairs: (0, 0.0, 0.0),
        )


def test_privilege_table_matches_exercise():
    assert AGENT_PRIVILEGES["requirements_extractor"] == frozenset()
    assert AGENT_PRIVILEGES["budget_searcher"] == frozenset({"search_budgets"})
    assert AGENT_PRIVILEGES["estimate_generator"] == frozenset({"derive_task_hours"})
    assert AGENT_PRIVILEGES["coherence_validator"] == frozenset({"validate_estimate"})
    assert AGENT_PRIVILEGES["supervisor"] == frozenset()
