# Session 14 — Supervisor multi-agent + human-in-the-loop

Reorganises the Session 13 pre-exercise estimation nodes behind a hand-built
supervisor (`StateGraph` + `Command`), with least-privilege tool access and a
human-review gate over the shared Postgres checkpointer.

## What lives where

| Piece | Path |
|-------|------|
| Graph | `app/domain/graph/supervisor/` |
| HTTP | `POST/GET /v1/estimate/supervisor*` |
| Runner | `scripts/run_supervisor_s14.py` |

The Session 13 live multi-agent graph (`/v1/estimate/graph*`) is untouched.

## Tool mapping

The exercise statement names `calculate_estimate`. Production S12 exposes
`derive_task_hours` (the skeleton `calculate_estimate` is student-only). The
privilege table therefore allows `derive_task_hours` for `estimate_generator`.

| Agent | Tools |
|-------|-------|
| `requirements_extractor` | none |
| `budget_searcher` | `search_budgets` |
| `estimate_generator` | `derive_task_hours` |
| `coherence_validator` | `validate_estimate` |
| `supervisor` | none (routes only) |

## Run

```bash
# Offline smoke (MemorySaver + stub retrieval + scripted supervisor LLM in tests)
uv run python scripts/run_supervisor_s14.py --memory --stub \
  --transcript exercises/session-14/sample_transcript_edge_case.txt \
  --out exercises/session-14/example_run_edge_case.txt

# Real path (needs OPENAI_API_KEY + ingested corpus + Postgres)
docker compose exec estimator python scripts/run_supervisor_s14.py \
  --transcript exercises/session-14/sample_transcript_edge_case.txt \
  --out exercises/session-14/example_run_edge_case.txt
```

The edge-case transcript is designed to trip low confidence / no-precedent so the
human gate pauses; the script auto-approves on resume and writes the full trail.
