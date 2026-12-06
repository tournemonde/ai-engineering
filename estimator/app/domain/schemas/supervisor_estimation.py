"""Public contract for the Session 14 supervisor estimate endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.graph.state import BudgetMatch, Component


class SupervisorEstimateRequest(BaseModel):
    """Payload for ``POST /v1/estimate/supervisor``."""

    transcript: str = Field(min_length=100, max_length=50_000)
    estimation_id: str | None = Field(default=None, max_length=128)


class SupervisorResumeRequest(BaseModel):
    """Payload for ``POST /v1/estimate/supervisor/{estimation_id}/resume``.

    ``decision`` shape (human review gate)::

        {"action": "approve"|"adjust"|"reject", "estimate": {...}?}
    """

    decision: dict[str, Any] = Field(default_factory=dict)


class SupervisorPendingGate(BaseModel):
    """The human gate a paused run is waiting on."""

    gate: str = "human_review"
    estimation_id: str
    payload: dict[str, Any] = Field(default_factory=dict)


class SupervisorRunState(BaseModel):
    """Snapshot of a supervisor run: awaiting human review, or completed.

    ``status`` is derived in the router when the run is paused
    (``awaiting_human_review``) — it is never stored as a mid-node canonical value.
    """

    estimation_id: str
    status: Literal[
        "awaiting_human_review",
        "validated",
        "needs_review",
        "adjusted",
        "rejected",
        "completed",
        "running",
    ]
    pending_gate: SupervisorPendingGate | None = None
    estimate: dict[str, Any] | None = None
    confidence: float | None = None
    validation: dict[str, Any] | None = None
    requirements: list[str] = Field(default_factory=list)
    components: list[Component] = Field(default_factory=list)
    budget_matches: list[BudgetMatch] = Field(default_factory=list)
    routing_history: list[dict[str, Any]] = Field(default_factory=list)
    agent_contributions: list[dict[str, Any]] = Field(default_factory=list)
    human_decision: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)
