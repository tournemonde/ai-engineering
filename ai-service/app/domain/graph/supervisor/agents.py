"""Specialist agents — pure ``state → partial update`` functions.

Each agent returns only the fields it owns. Control always returns to the
supervisor via a static edge in ``build.py`` (blackboard pattern).

* ``requirements_extractor`` — folds S13 extract + classify; no business tools.
* ``budget_searcher`` — ``search_budgets`` via ``guarded_dispatch`` (one call per component).
* ``estimate_generator`` — ``derive_task_hours`` per component + consolidation.
* ``coherence_validator`` — ``validate_estimate`` + deterministic 0..1 confidence.
"""

from __future__ import annotations

import logfire
import structlog

from app.config import get_settings
from app.domain.graph import nodes as s13_nodes
from app.domain.graph.state import BudgetMatch
from app.domain.graph.supervisor.privilege import guarded_dispatch
from app.domain.graph.supervisor.state import SupervisorState
from app.generation.rag.agent_retrieval import make_retrieval_backend
from app.generation.rag.task_hours import distance_weighted_consensus

log = structlog.get_logger()

HOURS_PER_DAY = 8.0
_AGENT = {
    "requirements": "requirements_extractor",
    "budget": "budget_searcher",
    "estimate": "estimate_generator",
    "coherence": "coherence_validator",
}


def _backend():
    settings = get_settings()
    return make_retrieval_backend(
        top_k=settings.AGENT_SEARCH_TOP_K,
        distance_threshold=settings.AGENT_SEARCH_DISTANCE_THRESHOLD,
    )


async def requirements_extractor(state: SupervisorState) -> dict:
    """Transcript → requirements + components (no business tools)."""
    with logfire.span("agent: requirements_extractor"):
        extracted = await s13_nodes.extract_requirements(state)  # type: ignore[arg-type]
        merged = {**state, **extracted}
        classified = await s13_nodes.classify_components(merged)  # type: ignore[arg-type]
        log.info(
            "supervisor_agent_requirements",
            requirements=len(extracted.get("requirements") or []),
            components=len(classified.get("components") or []),
        )
        return {**extracted, **classified}


async def budget_searcher(state: SupervisorState) -> dict:
    """Search historical budgets for each component via privileged search_budgets."""
    with logfire.span("agent: budget_searcher"):
        backend = _backend()
        components = state.get("components") or []
        matches: list[BudgetMatch] = []
        contributions: list[dict] = []
        errors: list[str] = []

        for component in components:
            query = f"{component['name']} ({component['category']})"
            raw_args = {
                "query": query,
                "filters": {
                    "sectors": None,
                    "component_type": component.get("category"),
                },
            }
            try:
                result = await guarded_dispatch(
                    _AGENT["budget"],
                    "search_budgets",
                    raw_args,
                    backend=backend,
                    consensus_fn=distance_weighted_consensus,
                )
            except Exception as exc:  # noqa: BLE001 — soft-fail one component.
                errors.append(f"search_budgets failed for {component['name']!r}: {exc}")
                continue

            if result.get("denied"):
                errors.append(result.get("summary", "search denied"))
                contributions.append(
                    {
                        "agent": _AGENT["budget"],
                        "tool": "search_budgets",
                        "args_digest": result.get("args_digest", ""),
                        "denied": True,
                    }
                )
                continue

            contributions.append(
                {
                    "agent": _AGENT["budget"],
                    "tool": "search_budgets",
                    "args_digest": result.get("args_digest", ""),
                    "denied": False,
                    "count": result.get("count", 0),
                }
            )
            for item in result.get("items") or []:
                hours = item.get("estimated_hours")
                if hours is None:
                    continue
                matches.append(
                    {
                        "component": component["name"],
                        "reference_budget_id": item.get("budget_id"),
                        "amount": float(hours),
                        "distance": float(item.get("distance", 0.0)),
                    }
                )

        log.info(
            "supervisor_agent_budget_searcher",
            components=len(components),
            matches=len(matches),
            errors=len(errors),
        )
        update: dict = {
            "budget_matches": matches,
            "agent_contributions": contributions,
        }
        if errors:
            update["errors"] = errors
        return update


def _matches_for(component: str, matches: list[BudgetMatch]) -> list[BudgetMatch]:
    target = s13_nodes._norm(component)
    return [m for m in matches if s13_nodes._norm(m["component"]) == target]


async def estimate_generator(state: SupervisorState) -> dict:
    """Derive per-component hours from neighbors, then consolidate into an estimate."""
    with logfire.span("agent: estimate_generator"):
        backend = _backend()
        components = state.get("components") or []
        matches = list(state.get("budget_matches") or [])
        contributions: list[dict] = []
        estimate_components: list[dict] = []
        total_days = 0.0
        grounded = 0

        for component in components:
            refs = _matches_for(component["name"], matches)
            neighbors = [
                {
                    "estimated_hours": int(round(m["amount"])),
                    "distance": float(m["distance"]),
                    "source_id": None,
                    "budget_id": m.get("reference_budget_id"),
                }
                for m in refs
            ]
            raw_args = {
                "module": component.get("category") or "general",
                "task": component["name"],
                "neighbors": neighbors,
            }
            result = await guarded_dispatch(
                _AGENT["estimate"],
                "derive_task_hours",
                raw_args,
                backend=backend,
                consensus_fn=distance_weighted_consensus,
            )
            contributions.append(
                {
                    "agent": _AGENT["estimate"],
                    "tool": "derive_task_hours",
                    "args_digest": result.get("args_digest", ""),
                    "denied": bool(result.get("denied")),
                    "has_match": bool(result.get("has_match")),
                }
            )

            if result.get("denied") or not result.get("has_match"):
                estimate_components.append(
                    {
                        "name": component["name"],
                        "category": component.get("category"),
                        "engineer_days": None,
                        "rationale": result.get("summary", "no historical analogs"),
                        "estimated_hours": None,
                        "reference_amounts": [m["amount"] for m in refs],
                    }
                )
                continue

            hours = float(result["estimated_hours"])
            days = round(hours / HOURS_PER_DAY)
            total_days += days
            grounded += 1
            estimate_components.append(
                {
                    "name": component["name"],
                    "category": component.get("category"),
                    "engineer_days": days,
                    "rationale": result.get("summary", ""),
                    "estimated_hours": hours,
                    "reference_amounts": [m["amount"] for m in refs],
                    "reliability": result.get("reliability"),
                }
            )

        estimate = {
            "components": estimate_components,
            "total_engineer_days": int(total_days) if grounded else None,
            "confidence": "high" if grounded == len(components) and grounded else (
                "medium" if grounded else "low"
            ),
            "summary": (
                f"{grounded}/{len(components)} components grounded from historical analogs"
            ),
        }
        log.info(
            "supervisor_agent_estimate_generator",
            components=len(components),
            grounded=grounded,
            total_engineer_days=estimate["total_engineer_days"],
        )
        return {"estimate": estimate, "agent_contributions": contributions}


async def coherence_validator(state: SupervisorState) -> dict:
    """Run validate_estimate and compute a deterministic 0..1 confidence score."""
    with logfire.span("agent: coherence_validator"):
        settings = get_settings()
        backend = _backend()
        estimate = state.get("estimate") or {}
        components = estimate.get("components") or []

        tool_components = []
        for c in components:
            hours = c.get("estimated_hours")
            if hours is None and c.get("engineer_days") is not None:
                hours = float(c["engineer_days"]) * HOURS_PER_DAY
            if hours is None:
                hours = 0.0
            tool_components.append(
                {
                    "name": c.get("name", "?"),
                    "estimated_hours": float(hours),
                    "reference_amounts": [
                        float(x) for x in (c.get("reference_amounts") or [])
                    ],
                }
            )
        total_hours = sum(c["estimated_hours"] for c in tool_components)

        result = await guarded_dispatch(
            _AGENT["coherence"],
            "validate_estimate",
            {"components": tool_components, "total_hours": total_hours},
            backend=backend,
            consensus_fn=distance_weighted_consensus,
        )

        issues = list(result.get("issues") or []) if not result.get("denied") else [
            result.get("summary", "validate denied")
        ]
        n = len(components) or 1
        grounded = sum(1 for c in components if c.get("reference_amounts"))
        grounded_ratio = grounded / n
        label = str(estimate.get("confidence") or "medium").lower()
        label_score = {"high": 1.0, "medium": 0.7, "low": 0.4}.get(label, 0.5)
        confidence = max(0.0, min(1.0, label_score * grounded_ratio - 0.1 * len(issues)))

        status = "validated" if result.get("ok") and confidence >= settings.SUPERVISOR_CONFIDENCE_THRESHOLD else "needs_review"
        validation = {
            "ok": bool(result.get("ok")),
            "issues": issues,
            "grounded_ratio": grounded_ratio,
            "summary": result.get("summary"),
        }
        contribution = {
            "agent": _AGENT["coherence"],
            "tool": "validate_estimate",
            "args_digest": result.get("args_digest", ""),
            "denied": bool(result.get("denied")),
            "ok": validation["ok"],
        }
        log.info(
            "supervisor_agent_coherence_validator",
            ok=validation["ok"],
            confidence=confidence,
            issues=len(issues),
            status=status,
        )
        update: dict = {
            "validation": validation,
            "confidence": confidence,
            "status": status,
            "agent_contributions": [contribution],
        }
        if issues:
            update["errors"] = issues
        return update
