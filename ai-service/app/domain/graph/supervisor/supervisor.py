"""Hand-built supervisor: digest → typed decision → Command.

Three brakes keep an LLM router safe in a cyclic graph:

1. ``SUPERVISOR_MAX_STEPS`` — hard ceiling on routing iterations.
2. Legality guard — reject a model choice that violates preconditions.
3. Deterministic ``_fallback_next`` ladder — used when the budget is exhausted
   or the model proposes something illegal.
"""

from __future__ import annotations

from typing import Literal

import logfire
import structlog
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.config import get_settings
from app.domain.graph.supervisor.state import SupervisorState

log = structlog.get_logger()

AgentName = Literal[
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
    "human_review_gate",
]

SUPERVISOR_DESTINATIONS = (
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
    "human_review_gate",
)

_SUPERVISOR_INSTRUCTIONS = """You coordinate a software estimation pipeline.
Given the current progress digest, choose the single specialist that must act next.

Rules:
- Requirements (and components) must be extracted before budgets are searched.
- Budgets must be searched before an estimate is produced.
- An estimate must exist before it can be validated.
- Choose "human_review_gate" only when the estimate has been produced AND validated.
Never choose a specialist whose work is already done.
"""


class SupervisorDecision(BaseModel):
    """Closed set of next-agent choices — validated, never free text."""

    next_agent: AgentName = Field(description="The specialist that must act next.")
    reason: str = Field(description="Why this specialist, in one sentence.")


def build_state_digest(state: SupervisorState) -> str:
    """Compact projection of the state — all the supervisor gets to see."""
    requirements = state.get("requirements") or []
    components = state.get("components") or []
    matches = state.get("budget_matches") or []
    history = state.get("routing_history") or []
    return (
        f"requirements_extracted: {len(requirements)} items\n"
        f"components_classified: {len(components)} items\n"
        f"budget_search_done: {_visited(state, 'budget_searcher')}\n"
        f"budget_matches_found: {len(matches)}\n"
        f"estimate_produced: {state.get('estimate') is not None}\n"
        f"validation_done: {state.get('validation') is not None}\n"
        f"routing_steps_so_far: {len(history)}"
    )


def _visited(state: SupervisorState, agent: str) -> bool:
    """True once the supervisor has dispatched this agent (via routing_history)."""
    return any(row.get("next_agent") == agent for row in (state.get("routing_history") or []))


def _is_legal(state: SupervisorState, next_agent: AgentName) -> bool:
    """Preconditions that must hold before a specialist may run."""
    if next_agent == "requirements_extractor":
        return not (state.get("requirements") and state.get("components"))
    if next_agent == "budget_searcher":
        return bool(state.get("components")) and not _visited(state, "budget_searcher")
    if next_agent == "estimate_generator":
        # Completed search (visited), not necessarily non-empty matches — a project
        # with no precedent still gets an ungrounded estimate instead of looping.
        return _visited(state, "budget_searcher") and state.get("estimate") is None
    if next_agent == "coherence_validator":
        return state.get("estimate") is not None and state.get("validation") is None
    if next_agent == "human_review_gate":
        return state.get("validation") is not None
    return False


def _fallback_next(state: SupervisorState) -> AgentName:
    """Deterministic ladder when the model is wrong or the budget is exhausted."""
    if not (state.get("requirements") and state.get("components")):
        return "requirements_extractor"
    if not _visited(state, "budget_searcher"):
        return "budget_searcher"
    if state.get("estimate") is None:
        return "estimate_generator"
    if state.get("validation") is None:
        return "coherence_validator"
    return "human_review_gate"


def _next_step(state: SupervisorState) -> int:
    history = state.get("routing_history") or []
    if not history:
        return 1
    return max(int(row.get("step", 0)) for row in history) + 1


async def supervisor(state: SupervisorState) -> Command[AgentName]:
    """Decide the next specialist; every choice is visible in routing_history."""
    settings = get_settings()
    step = _next_step(state)
    history_len = len(state.get("routing_history") or [])

    with logfire.span("supervisor.route") as span:
        if history_len >= settings.SUPERVISOR_MAX_STEPS:
            nxt: AgentName = "human_review_gate"
            reason = "routing_budget_exhausted"
            source = "max_steps"
            span.set_attribute("routing_budget_exhausted", True)
        else:
            digest = build_state_digest(state)
            from app.dependencies import get_llm_wrapper

            wrapper = get_llm_wrapper()
            try:
                decision, _meta = await __import__("asyncio").to_thread(
                    wrapper.complete_structured,
                    system_prompt=_SUPERVISOR_INSTRUCTIONS,
                    user_message=digest,
                    response_model=SupervisorDecision,
                    model_override=settings.SUPERVISOR_ROUTER_MODEL,
                )
                nxt = decision.next_agent
                reason = decision.reason
                source = "llm"
                if not _is_legal(state, nxt):
                    span.set_attribute("illegal_choice", nxt)
                    nxt = _fallback_next(state)
                    reason = f"illegal:{decision.next_agent}; fallback:{nxt}"
                    source = "legality_guard"
            except Exception as exc:  # noqa: BLE001 — never stall the graph on router errors.
                log.warning("supervisor_llm_failed", error=str(exc)[:200])
                nxt = _fallback_next(state)
                reason = f"llm_error:{type(exc).__name__}; fallback:{nxt}"
                source = "fallback"

        span.set_attribute("next_agent", nxt)
        span.set_attribute("reason", reason)
        span.set_attribute("source", source)
        log.info(
            "supervisor_route",
            step=step,
            next_agent=nxt,
            reason=reason,
            source=source,
        )
        return Command(
            goto=nxt,
            update={
                "routing_history": [
                    {
                        "step": step,
                        "next_agent": nxt,
                        "reason": reason,
                        "source": source,
                    }
                ],
            },
        )
