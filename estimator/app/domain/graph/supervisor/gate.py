"""Human-in-the-loop gate — ``interrupt()`` before any write.

A paused run persists on the Session 13 checkpointer. On resume LangGraph
re-executes the WHOLE node, so this gate must not do side effects before
``interrupt()`` — evaluate the trigger, interrupt (or skip), then write.
"""

from __future__ import annotations

import logfire
import structlog
from langgraph.types import interrupt

from app.config import get_settings
from app.domain.graph.supervisor.state import SupervisorState

log = structlog.get_logger()

HOURS_PER_DAY = 8.0


def review_reasons(state: SupervisorState) -> list[str]:
    """Pure trigger conditions — evaluable booleans over the blackboard."""
    settings = get_settings()
    reasons: list[str] = []

    confidence = state.get("confidence")
    if confidence is not None and confidence < settings.SUPERVISOR_CONFIDENCE_THRESHOLD:
        reasons.append(
            f"low_confidence:{confidence:.2f}<{settings.SUPERVISOR_CONFIDENCE_THRESHOLD}"
        )

    matches = state.get("budget_matches") or []
    if not matches:
        reasons.append("no_precedent")

    validation = state.get("validation") or {}
    grounded_ratio = float(validation.get("grounded_ratio") or 0.0)
    if grounded_ratio < settings.SUPERVISOR_MIN_GROUNDED_RATIO:
        reasons.append(
            f"low_grounded_ratio:{grounded_ratio:.2f}"
            f"<{settings.SUPERVISOR_MIN_GROUNDED_RATIO}"
        )

    estimate = state.get("estimate") or {}
    if estimate and matches and _outside_historical_band(estimate, matches):
        reasons.append("outside_historical_band")

    issues = validation.get("issues") or []
    if issues:
        reasons.append(f"validation_issues:{len(issues)}")

    return reasons


def _outside_historical_band(estimate: dict, matches: list[dict]) -> bool:
    """True when the total engineer-days sits far outside the historical band."""
    total_days = estimate.get("total_engineer_days")
    if total_days is None:
        return False
    ref_days = [m["amount"] / HOURS_PER_DAY for m in matches if m.get("amount") is not None]
    if not ref_days:
        return False
    n = max(1, len(estimate.get("components") or []))
    low = (min(ref_days) * 0.5) * n
    high = (max(ref_days) * 2.0) * n
    return not (low <= float(total_days) <= high)


async def human_review_gate(state: SupervisorState) -> dict:
    """Pause when review is required; otherwise end cleanly.

    Resume decision shape::

        {"action": "approve"|"adjust"|"reject", "estimate": {...}?}
    """
    reasons = review_reasons(state)
    if not reasons:
        log.info("human_review_skipped", confidence=state.get("confidence"))
        return {"status": state.get("status") or "validated"}

    # interrupt() FIRST — resume re-runs the whole node from the top.
    decision = interrupt(
        {
            "gate": "human_review",
            "estimation_id": state.get("estimation_id"),
            "reason": "review_required",
            "review_reasons": reasons,
            "estimate": state.get("estimate"),
            "confidence": state.get("confidence"),
            "validation": state.get("validation"),
            "budget_matches": state.get("budget_matches") or [],
        }
    )

    with logfire.span("gate: human_review"):
        decision = decision or {}
        if not isinstance(decision, dict):
            decision = {"action": decision}
        action = str(decision.get("action") or decision.get("decision") or "approve").lower()
        if action in {"reject", "rejected"}:
            status = "rejected"
        elif action in {"adjust", "adjusted"}:
            status = "adjusted"
        else:
            status = "validated"

        log.info("human_review_resumed", status=status, reasons=reasons)
        update: dict = {"human_decision": decision, "status": status}
        if decision.get("estimate"):
            update["estimate"] = decision["estimate"]
        return update
