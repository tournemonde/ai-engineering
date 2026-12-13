"""End-to-end supervisor graph with MemorySaver (network-free)."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.domain.graph.supervisor.build import build_supervisor_graph
from tests.domain.graph.supervisor.conftest import (
    TRANSCRIPT,
    FakeWrapper,
    install_stub_backend,
)


@pytest.mark.asyncio
async def test_supervisor_pauses_at_human_gate_and_resumes(monkeypatch):
    install_stub_backend(monkeypatch)
    wrapper = FakeWrapper()

    monkeypatch.setattr(
        "app.dependencies.get_llm_wrapper",
        lambda: wrapper,
    )
    # nodes.py also imports get_llm_wrapper locally inside the functions via
    # ``from app.dependencies import get_llm_wrapper`` — patching the module attr
    # on dependencies is enough for that import.

    graph = build_supervisor_graph(MemorySaver())
    estimation_id = "s14-test-1"
    config = {"configurable": {"thread_id": f"s14:{estimation_id}"}}

    await graph.ainvoke(
        {"transcript": TRANSCRIPT, "estimation_id": estimation_id},
        config,
    )
    snapshot = await graph.aget_state(config)
    assert snapshot.next, "expected pause at human_review_gate"
    values = snapshot.values or {}
    assert values.get("estimate") is not None
    assert values.get("validation") is not None
    assert any(
        row.get("next_agent") == "human_review_gate"
        for row in (values.get("routing_history") or [])
    )

    await graph.ainvoke(Command(resume={"action": "approve"}), config)
    snapshot = await graph.aget_state(config)
    assert not snapshot.next
    assert (snapshot.values or {}).get("human_decision", {}).get("action") == "approve"
    assert (snapshot.values or {}).get("status") == "validated"


@pytest.mark.asyncio
async def test_illegal_route_falls_back(monkeypatch):
    """If the model skips ahead, legality guard rewrites to the ladder."""
    install_stub_backend(monkeypatch)
    # First decision illegally asks for estimate before requirements exist.
    wrapper = FakeWrapper(
        route_sequence=[
            "estimate_generator",  # illegal → fallback requirements_extractor
            "budget_searcher",
            "estimate_generator",
            "coherence_validator",
            "human_review_gate",
        ]
    )
    monkeypatch.setattr("app.dependencies.get_llm_wrapper", lambda: wrapper)

    graph = build_supervisor_graph(MemorySaver())
    config = {"configurable": {"thread_id": "s14:illegal"}}
    await graph.ainvoke(
        {"transcript": TRANSCRIPT, "estimation_id": "illegal"},
        config,
    )
    snapshot = await graph.aget_state(config)
    history = (snapshot.values or {}).get("routing_history") or []
    assert history, "expected at least one routing row"
    assert history[0]["next_agent"] == "requirements_extractor"
    assert history[0]["source"] == "legality_guard"
