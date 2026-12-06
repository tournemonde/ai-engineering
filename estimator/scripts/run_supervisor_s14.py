#!/usr/bin/env python3
"""Session 14 — run the supervisor estimation graph end to end.

Drives ``build_supervisor_graph`` until the human-review gate, then auto-approves
with ``Command(resume=...)`` so a full trail (routing + contributions + decision)
is written to ``--out``.

Variants::

    # Offline-ish: MemorySaver + stub retrieval (still needs OPENAI_API_KEY unless
    # you monkeypatch the supervisor LLM in tests)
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


def _install_stub_retrieval() -> None:
    """Replace the retrieval backend with canned historical items (DB-free)."""
    from app.domain.graph.supervisor import agents as agents_mod

    async def _stub_backend(query: str, sectors):  # noqa: ANN001
        # Sparse / far matches so the edge-case still looks weakly grounded.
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


def _render(state: dict, *, paused: bool, estimation_id: str) -> str:
    lines = [
        "=" * 78,
        "SESSION 14 — SUPERVISOR MULTI-AGENT RUN",
        "=" * 78,
        f"estimation_id : {estimation_id}",
        f"paused        : {paused}",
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
    lines.append("HUMAN DECISION")
    lines.append(f"  {state.get('human_decision')}")
    lines.append("")
    lines.append("ERRORS")
    for e in state.get("errors") or []:
        lines.append(f"  - {e}")
    lines.append("=" * 78)
    return "\n".join(lines)


async def _run(args: argparse.Namespace) -> int:
    configure_logfire(None)
    transcript = Path(args.transcript).read_text(encoding="utf-8")
    estimation_id = args.estimation_id or str(uuid4())

    if args.stub:
        _install_stub_retrieval()

    if args.memory:
        from langgraph.checkpoint.memory import MemorySaver

        checkpointer = MemorySaver()
        graph = build_supervisor_graph(checkpointer)
    else:
        from app.domain.graph.checkpointer import open_checkpointer

        async with open_checkpointer() as checkpointer:
            graph = build_supervisor_graph(checkpointer)
            return await _drive(graph, transcript, estimation_id, args.out)

    return await _drive(graph, transcript, estimation_id, args.out)


async def _drive(graph, transcript: str, estimation_id: str, out: str | None) -> int:
    config = {"configurable": {"thread_id": f"s14:{estimation_id}"}}
    await graph.ainvoke(
        {"transcript": transcript, "estimation_id": estimation_id},
        config,
    )
    snapshot = await graph.aget_state(config)
    paused = bool(snapshot.next)

    if paused:
        await graph.ainvoke(Command(resume={"action": "approve"}), config)
        snapshot = await graph.aget_state(config)
        paused = bool(snapshot.next)

    text = _render(snapshot.values or {}, paused=paused, estimation_id=estimation_id)
    print(text)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--estimation-id", type=str, default=None)
    parser.add_argument("--memory", action="store_true", help="Use MemorySaver")
    parser.add_argument("--stub", action="store_true", help="Stub retrieval backend")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
