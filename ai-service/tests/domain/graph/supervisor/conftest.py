"""Shared fakes for the supervisor graph tests (network-free)."""

from __future__ import annotations

from app.domain.graph.schemas import (
    ComponentClassification,
    ComponentModel,
    RequirementsExtraction,
)
from app.domain.graph.supervisor.supervisor import SupervisorDecision

TRANSCRIPT = "A" * 200


class FakeWrapper:
    """Scripted ``complete_structured`` keyed on the response model."""

    def __init__(self, *, route_sequence: list[str] | None = None) -> None:
        # SupervisorDecision sequence; exhausted → fallback is exercised by legality.
        self.route_sequence = list(
            route_sequence
            or [
                "requirements_extractor",
                "budget_searcher",
                "estimate_generator",
                "coherence_validator",
                "human_review_gate",
            ]
        )
        self.calls: list[str] = []

    def complete_structured(self, *, system_prompt, user_message, response_model, **kwargs):
        self.calls.append(response_model.__name__)
        meta = {"model": "fake", "provider": "fake", "latency_ms": 1}
        if response_model is RequirementsExtraction:
            return (
                RequirementsExtraction(
                    requirements=[
                        "QKD telemetry ingestion pipeline",
                        "COBOL Customs bridge",
                        "Realtime multi-language panel",
                    ]
                ),
                meta,
            )
        if response_model is ComponentClassification:
            return (
                ComponentClassification(
                    components=[
                        ComponentModel(name="QKD telemetry", category="integration"),
                        ComponentModel(name="Customs bridge", category="integration"),
                        ComponentModel(name="Realtime panel", category="frontend"),
                    ]
                ),
                meta,
            )
        if response_model is SupervisorDecision:
            if self.route_sequence:
                nxt = self.route_sequence.pop(0)
            else:
                nxt = "human_review_gate"
            return (
                SupervisorDecision(next_agent=nxt, reason=f"scripted:{nxt}"),  # type: ignore[arg-type]
                meta,
            )
        raise AssertionError(f"unexpected response_model {response_model!r}")


def make_stub_backend(*, empty: bool = True):
    """Canned retrieval. Default empty → no_precedent so the HITL gate pauses."""

    async def _backend(query: str, sectors):  # noqa: ANN001
        if empty:
            return []
        return [
            {
                "id": 1,
                "budget_id": "stub-1",
                "estimated_hours": 80,
                "distance": 0.5,
                "text": f"analog for {query}",
            }
        ]

    return _backend


def install_stub_backend(monkeypatch, *, empty: bool = True) -> None:
    from app.domain.graph.supervisor import agents as agents_mod

    backend = make_stub_backend(empty=empty)
    monkeypatch.setattr(
        agents_mod,
        "make_retrieval_backend",
        lambda **kwargs: backend,
    )
