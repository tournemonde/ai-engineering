#!/usr/bin/env python3
"""Session 14 — run the supervisor estimation graph end to end.

Drives ``build_supervisor_graph`` until the human-review gate, then auto-approves
with ``Command(resume=...)`` so a full trail (routing + contributions + decision)
is written to ``--out``.

Variants::

    # Deliverable HITL trace (MemorySaver + empty stub → no_precedent pause)
    uv run python scripts/run_supervisor_s14.py --memory --stub \\
        --transcript exercises/session-14/sample_transcript_edge_case.txt \\
        --out exercises/session-14/example_run_edge_case.txt

    # Full path inside docker (Postgres checkpointer + real retrieval)
    docker compose exec estimator python scripts/run_supervisor_s14.py \\
        --transcript exercises/session-14/sample_transcript_edge_case.txt \\
        --out exercises/session-14/example_run_edge_case.txt
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from langgraph.types import Command  # noqa: E402

from app.domain.graph.observability import configure_logfire  # noqa: E402
from app.domain.graph.supervisor.build import build_supervisor_graph  # noqa: E402

DEFAULT_TRANSCRIPT = (
    REPO_ROOT / "exercises" / "session-14" / "sample_transcript_edge_case.txt"
)


def _install_stub_retrieval(*, empty: bool = True) -> None:
    """Replace the retrieval backend (DB-free).

    Default ``empty=True`` returns no historical items so the HITL gate trips on
    ``no_precedent`` / low grounded ratio — what the edge-case deliverable needs.
    Pass ``empty=False`` for a sparse analog that can still complete without pause.
    """
    from app.domain.graph.supervisor import agents as agents_mod

    async def _stub_backend(query: str, sectors):  # noqa: ANN001
        if empty:
            return []
        return [
            {
                "id": 1,
                "budget_id": "stub-budget-1",
                "estimated_hours": 120,
                "distance": 0.55,
                "text": f"loose analog for {query}",
            }
        ]

    agents_mod.make_retrieval_backend = lambda **kwargs: _stub_backend  # type: ignore[assignment]


def _render(
    state: dict,
    *,
    estimation_id: str,
    hitl_paused: bool,
    interrupt_payload: dict | None,
    final_paused: bool,
) -> str:
    lines = [
        "=" * 78,
        "SESSION 14 — SUPERVISOR MULTI-AGENT RUN",
        "=" * 78,
        f"estimation_id : {estimation_id}",
        f"hitl_paused   : {hitl_paused}",
        f"final_paused  : {final_paused}",
        f"status        : {state.get('status')}",
        f"confidence    : {state.get('confidence')}",
        "",
        "ROUTING HISTORY",
    ]
    for row in state.get("routing_history") or []:
        lines.append(
            f"  step {row.get('step')}: → {row.get('next_agent')} "
            f"[{row.get('source')}] {row.get('reason')}"
        )
    lines.append("")
    lines.append("AGENT CONTRIBUTIONS")
    for row in state.get("agent_contributions") or []:
        lines.append(
            f"  {row.get('agent')}.{row.get('tool')} "
            f"denied={row.get('denied')} digest={str(row.get('args_digest', ''))[:12]}…"
        )
    lines.append("")
    lines.append("REQUIREMENTS")
    for r in state.get("requirements") or []:
        lines.append(f"  - {r}")
    lines.append("")
    lines.append("COMPONENTS")
    for c in state.get("components") or []:
        lines.append(f"  - {c.get('name')} [{c.get('category')}]")
    lines.append("")
    lines.append(f"BUDGET MATCHES: {len(state.get('budget_matches') or [])}")
    lines.append("")
    lines.append("ESTIMATE")
    estimate = state.get("estimate") or {}
    lines.append(f"  total_engineer_days: {estimate.get('total_engineer_days')}")
    lines.append(f"  confidence_label  : {estimate.get('confidence')}")
    for c in estimate.get("components") or []:
        lines.append(
            f"  - {c.get('name')}: {c.get('engineer_days')}d "
            f"(hours={c.get('estimated_hours')})"
        )
    lines.append("")
    lines.append("VALIDATION")
    lines.append(f"  {state.get('validation')}")
    lines.append("")
    lines.append("HITL INTERRUPT (status would be awaiting_human_review)")
    if hitl_paused and interrupt_payload:
        lines.append(f"  gate           : {interrupt_payload.get('gate')}")
        lines.append(f"  reason         : {interrupt_payload.get('reason')}")
        lines.append(f"  review_reasons : {interrupt_payload.get('review_reasons')}")
        lines.append(f"  confidence     : {interrupt_payload.get('confidence')}")
    elif hitl_paused:
        lines.append("  (paused but interrupt payload missing)")
    else:
        lines.append("  (gate skipped — no review reasons)")
    lines.append("")
    lines.append("HUMAN DECISION (after resume)")
    lines.append(f"  {state.get('human_decision')}")
    lines.append("")
    lines.append("ERRORS")
    for e in state.get("errors") or []:
        lines.append(f"  - {e}")
    lines.append("=" * 78)
    return "\n".join(lines)


async def _await_human_decision(path: Path, pending_path: Path, payload: dict) -> dict:
    """Write the interrupt payload and poll until the human decision file appears."""
    import json
    import time

    pending_path.write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"HITL paused — pending review written to {pending_path}", flush=True)
    print(
        f"Waiting for your decision file: {path}\n"
        '  Example: {"action": "approve"}\n'
        '           {"action": "reject"}\n'
        '           {"action": "adjust", "estimate": {...}}\n',
        flush=True,
    )
    while not path.exists():
        await asyncio.sleep(1.0)
    # Allow the writer to finish flushing.
    time.sleep(0.2)
    decision = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(decision, dict):
        raise SystemExit(f"Decision file must be a JSON object, got {type(decision)}")
    print(f"Resuming with decision: {decision}", flush=True)
    return decision


async def _drive(
    graph,
    transcript: str,
    estimation_id: str,
    out: str | None,
    *,
    decision: dict | None,
    wait_decision: Path | None,
) -> int:
    config = {"configurable": {"thread_id": f"s14:{estimation_id}"}}
    await graph.ainvoke(
        {"transcript": transcript, "estimation_id": estimation_id},
        config,
    )
    snapshot = await graph.aget_state(config)
    hitl_paused = bool(snapshot.next)
    interrupt_payload: dict | None = None
    if hitl_paused:
        interrupts = getattr(snapshot, "interrupts", None) or ()
        if interrupts:
            interrupt_payload = interrupts[0].value or {}

        if wait_decision is not None:
            pending_path = wait_decision.with_suffix(
                wait_decision.suffix + ".pending.json"
            )
            if wait_decision.suffix == "":
                pending_path = Path(str(wait_decision) + ".pending.json")
            human_decision = await _await_human_decision(
                wait_decision,
                pending_path,
                interrupt_payload or {},
            )
        elif decision is not None:
            human_decision = decision
        else:
            human_decision = {"action": "approve"}

        await graph.ainvoke(Command(resume=human_decision), config)
        snapshot = await graph.aget_state(config)

    final_paused = bool(snapshot.next)
    text = _render(
        snapshot.values or {},
        estimation_id=estimation_id,
        hitl_paused=hitl_paused,
        interrupt_payload=interrupt_payload,
        final_paused=final_paused,
    )
    print(text)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}")
    if not hitl_paused:
        print(
            "WARNING: HITL gate did not pause — deliverable trace incomplete.",
            file=sys.stderr,
        )
        return 2
    return 0


async def _run(args: argparse.Namespace) -> int:
    configure_logfire(None)
    transcript = Path(args.transcript).read_text(encoding="utf-8")
    estimation_id = args.estimation_id or str(uuid4())

    if args.stub:
        _install_stub_retrieval(empty=not args.stub_with_analogs)

    decision: dict | None = None
    if args.decision:
        import json

        decision = json.loads(args.decision)

    wait_decision = Path(args.wait_decision) if args.wait_decision else None

    drive_kwargs = {
        "decision": decision,
        "wait_decision": wait_decision,
    }

    if args.memory:
        from langgraph.checkpoint.memory import MemorySaver

        checkpointer = MemorySaver()
        graph = build_supervisor_graph(checkpointer)
    else:
        from app.domain.graph.checkpointer import open_checkpointer

        async with open_checkpointer() as checkpointer:
            graph = build_supervisor_graph(checkpointer)
            return await _drive(
                graph, transcript, estimation_id, args.out, **drive_kwargs
            )

    return await _drive(graph, transcript, estimation_id, args.out, **drive_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--estimation-id", type=str, default=None)
    parser.add_argument("--memory", action="store_true", help="Use MemorySaver")
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Stub retrieval (empty by default → no_precedent HITL pause)",
    )
    parser.add_argument(
        "--stub-with-analogs",
        action="store_true",
        help="With --stub, return sparse analogs instead of empty results",
    )
    parser.add_argument(
        "--decision",
        type=str,
        default=None,
        help='JSON decision for resume, e.g. {"action":"approve"}',
    )
    parser.add_argument(
        "--wait-decision",
        type=str,
        default=None,
        help="Path to a JSON decision file; script pauses at HITL until it appears",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
