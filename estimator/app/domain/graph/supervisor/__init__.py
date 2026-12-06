"""Session 14 — supervisor multi-agent estimation graph.

A NEW graph that coexists with the Session 13 live multi-agent flow. Control
flow is owned by a hand-built supervisor (``StateGraph`` + ``Command``); each
specialist has least-privilege access to S12 tools; a human-review gate pauses
via ``interrupt()`` on the shared Postgres checkpointer.
"""

from __future__ import annotations

from app.domain.graph.supervisor.build import build_supervisor_graph

__all__ = ["build_supervisor_graph"]
