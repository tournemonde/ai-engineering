"""SupervisorState — EstimationState plus audit / routing accumulators.

``SupervisorState`` subclasses the Session 13 ``EstimationState`` so the S13
``operator.add`` reducers (``budget_matches``, ``errors``) come for free. Two
extra KEYED accumulators are resume-safe (a re-entered node must not duplicate
rows the way a plain ``operator.add`` would):

* ``agent_contributions`` — audit trail of tool calls (key includes ``args_digest``
  because one agent may call one tool once per component).
* ``routing_history`` — one row per supervisor decision (keyed by ``step``).
"""

from __future__ import annotations

from typing import Annotated, Optional

from app.domain.graph.state import EstimationState


def merge_agent_contributions(
    existing: list[dict] | None, new: list[dict] | None
) -> list[dict]:
    """Keyed reducer: ``(agent, tool, args_digest)`` → last-write-wins."""
    by_key: dict[tuple[str, str, str], dict] = {}
    for row in existing or []:
        key = (
            str(row.get("agent", "")),
            str(row.get("tool", "")),
            str(row.get("args_digest", "")),
        )
        by_key[key] = row
    for row in new or []:
        key = (
            str(row.get("agent", "")),
            str(row.get("tool", "")),
            str(row.get("args_digest", "")),
        )
        by_key[key] = row
    return list(by_key.values())


def merge_routing_history(
    existing: list[dict] | None, new: list[dict] | None
) -> list[dict]:
    """Keyed reducer: ``step`` → last-write-wins (idempotent across resume)."""
    by_step: dict[int, dict] = {}
    for row in existing or []:
        step = int(row.get("step", -1))
        by_step[step] = row
    for row in new or []:
        step = int(row.get("step", -1))
        by_step[step] = row
    return [by_step[k] for k in sorted(by_step)]


class SupervisorState(EstimationState, total=False):
    """Shared blackboard for the supervisor topology."""

    # Deterministic confidence set by coherence_validator (0..1).
    confidence: Optional[float]
    # Raw validate_estimate envelope (+ issues).
    validation: Optional[dict]
    # Human resume payload (approve / adjust / reject).
    human_decision: Optional[dict]

    # Audit + routing accumulators (keyed reducers — resume-safe).
    agent_contributions: Annotated[list[dict], merge_agent_contributions]
    routing_history: Annotated[list[dict], merge_routing_history]
