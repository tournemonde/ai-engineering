"""Compile the supervisor star graph (Session 14).

Topology::

    START → supervisor
    supervisor ──Command(goto)──▶ {requirements_extractor, budget_searcher,
                                   estimate_generator, coherence_validator,
                                   human_review_gate}
    each specialist ──static edge──▶ supervisor
    human_review_gate ──static edge──▶ END

Destinations are declared explicitly on the supervisor node because every module
uses ``from __future__ import annotations``, which makes ``Command[Literal[...]]``
a runtime string and inference unreliable.
"""

from __future__ import annotations

import structlog
from langgraph.graph import END, START, StateGraph

from app.domain.graph.supervisor.agents import (
    budget_searcher,
    coherence_validator,
    estimate_generator,
    requirements_extractor,
)
from app.domain.graph.supervisor.gate import human_review_gate
from app.domain.graph.supervisor.state import SupervisorState
from app.domain.graph.supervisor.supervisor import SUPERVISOR_DESTINATIONS, supervisor

log = structlog.get_logger()

_SPECIALISTS = (
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
)


def build_supervisor_graph(checkpointer=None):
    """Build and compile the supervisor multi-agent graph.

    ``checkpointer`` persists state per ``thread_id`` (shared Postgres saver with
    S13 in the app; ``MemorySaver`` in tests). Required for HITL pause/resume.
    """
    builder = StateGraph(SupervisorState)

    builder.add_node(
        "supervisor",
        supervisor,
        destinations=list(SUPERVISOR_DESTINATIONS),
    )
    builder.add_node("requirements_extractor", requirements_extractor)
    builder.add_node("budget_searcher", budget_searcher)
    builder.add_node("estimate_generator", estimate_generator)
    builder.add_node("coherence_validator", coherence_validator)
    builder.add_node("human_review_gate", human_review_gate)

    builder.add_edge(START, "supervisor")
    for name in _SPECIALISTS:
        builder.add_edge(name, "supervisor")
    builder.add_edge("human_review_gate", END)

    log.info("supervisor_graph_built", specialists=list(_SPECIALISTS))
    return builder.compile(checkpointer=checkpointer)
