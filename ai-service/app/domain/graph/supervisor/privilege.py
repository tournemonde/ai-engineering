"""Least-privilege tool dispatch (Session 14 Level 3).

Each specialist declares the business tools it MAY call. ``guarded_dispatch``
checks the allowlist BEFORE delegating to the S12 ``dispatch_tool``, then emits
an ``agent_action`` structlog event so a full run is reconstructible from logs.
A denied call never reaches ``dispatch_tool``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import structlog

from app.config import get_settings
from app.generation.agentic.agent_tools import ConsensusFn, RetrievalBackend, dispatch_tool

log = structlog.get_logger()

# Agent → frozenset of tool names it is allowed to invoke. The supervisor and the
# requirements extractor hold NO business tools on purpose.
AGENT_PRIVILEGES: dict[str, frozenset[str]] = {
    "requirements_extractor": frozenset(),
    "budget_searcher": frozenset({"search_budgets"}),
    # Production name is derive_task_hours (S12); the exercise statement's
    # ``calculate_estimate`` is only the student skeleton.
    "estimate_generator": frozenset({"derive_task_hours"}),
    "coherence_validator": frozenset({"validate_estimate"}),
    "supervisor": frozenset(),
}


class PrivilegeViolation(Exception):
    """Raised when ``SUPERVISOR_PRIVILEGE_STRICT`` is on and an agent overreaches."""

    def __init__(self, agent: str, tool: str) -> None:
        self.agent = agent
        self.tool = tool
        super().__init__(f"agent {agent!r} is not allowed to call tool {tool!r}")


def args_digest(raw_args: dict[str, Any]) -> str:
    """Stable SHA-256 of the tool arguments (identity without dumping the payload)."""
    payload = json.dumps(raw_args, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _preview(raw_args: dict[str, Any], *, chars: int) -> str:
    text = json.dumps(raw_args, sort_keys=True, default=str)
    if len(text) <= chars:
        return text
    return text[:chars] + "…"


async def guarded_dispatch(
    agent: str,
    tool: str,
    raw_args: dict[str, Any],
    *,
    backend: RetrievalBackend,
    consensus_fn: ConsensusFn,
) -> dict[str, Any]:
    """Check privilege, then dispatch; always emit an ``agent_action`` audit event."""
    settings = get_settings()
    allowed = AGENT_PRIVILEGES.get(agent, frozenset())
    digest = args_digest(raw_args)
    preview = _preview(raw_args, chars=settings.SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS)

    if tool not in allowed:
        log.warning(
            "agent_action",
            agent=agent,
            tool=tool,
            allowed=False,
            args_digest=digest,
            args_preview=preview,
            result="denied",
        )
        if settings.SUPERVISOR_PRIVILEGE_STRICT:
            raise PrivilegeViolation(agent, tool)
        return {
            "ok": False,
            "denied": True,
            "agent": agent,
            "tool": tool,
            "args_digest": digest,
            "summary": f"denied: {agent!r} may not call {tool!r}",
        }

    result = await dispatch_tool(
        tool, raw_args, backend=backend, consensus_fn=consensus_fn
    )
    log.info(
        "agent_action",
        agent=agent,
        tool=tool,
        allowed=True,
        args_digest=digest,
        args_preview=preview,
        result_summary=(result.get("summary") if isinstance(result, dict) else None),
    )
    # Stamp the digest so callers can append a keyed contribution row.
    if isinstance(result, dict):
        result = {**result, "args_digest": digest, "tool": tool, "agent": agent}
    return result
