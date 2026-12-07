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
# Deliverable HITL trace: empty stub → no_precedent → pause → auto-approve resume
uv run python scripts/run_supervisor_s14.py --memory --stub \
  --transcript exercises/session-14/sample_transcript_edge_case.txt \
  --out exercises/session-14/example_run_edge_case.txt

# Real path (needs OPENAI_API_KEY + ingested corpus + Postgres)
docker compose exec estimator python scripts/run_supervisor_s14.py \
  --transcript exercises/session-14/sample_transcript_edge_case.txt \
  --out exercises/session-14/example_run_edge_case.txt
```

`--stub` returns **no** historical items by default so the gate always trips on
`no_precedent` / low grounded ratio (what the edge-case deliverable needs). Use
`--stub-with-analogs` if you want sparse canned matches instead. The script
auto-approves on resume and writes the full trail (interrupt payload + decision).

