# AI Service performance & correctness follow-ups

Backlog of issues found during the perf/transactional review that weren't shipped in Waves 1 and 2. Ordered by ROI at the current scale (single user, 40 RPM NVIDIA cap, correctness > speed).

## Status of completed work

| Wave | Commit | What landed |
|---|---|---|
| 1 | `f1accb1` | Failed-run audit, document unique constraint, non-blocking `/events/index-sync`, per-page reindex commits, dedup log |
| 1 hardening | `6952fe2` | `claimed_at` lease/heartbeat fixes stuck `RUNNING` jobs; `auto_create_schema` now applies new constraints + verifies them at startup; audit log includes new run id; `prompt_version` captured from in-flight run; `error_message` capped at 2k |
| 2 | `a1e2bd2` | DB pool tuning (20+20, configurable) + commit `AIRun(STARTED)` before the LLM call so the connection returns to the pool during the 30-120s provider call; FAILED status now committed in-session, with the fresh-session audit as a safety net |

---

## Tier A — small wins, do these first

### A1. Cap repair prompt size + log when repair fires *(originally #11)*

**Files:** `app/llm/base.py`, `app/llm/providers.py`

**Why:** When JSON validation fails, the repair call embeds the full raw model output back into the prompt. For a reasoning model returning 2k tokens, that's multi-KB and counts against the same NVIDIA quota. No metric exists today, so you can't tell how often repair fires.

**Plan:**
- Add module constant `MAX_REPAIR_RAW_OUTPUT_CHARS = 4000`. Truncate `raw` before splicing it into the repair user message (in both `ChatModel.generate_structured` base impl and the `GroqChatModel.generate_structured` override).
- Add `logger.warning("Repair attempt fired provider=%s model=%s schema=%s raw_len=%d", ...)` on every fallback so you can grep for it.
- No new tests required; existing `test_llm_base_providers_extended.py` should keep passing.

### A2. `pg_advisory_xact_lock` around `auto_create_schema` DDL *(originally #12)*

**Files:** `app/runtime.py`

**Why:** Two instances racing on `CREATE EXTENSION` / `ADD CONSTRAINT` can collide. Idempotent SQL mostly hides it, but you'll occasionally see scary errors at boot.

**Plan:**
- Wrap the DDL block in `_bootstrap_schema_constraints` and `_verify_required_constraints` with `SELECT pg_advisory_xact_lock(<stable-int>)` (e.g. `0x4E76` for "Nv"). The lock auto-releases at commit.
- ~10 lines.

### A3. Verify both failure-commit paths route through `_MAX_RUN_ERROR_MESSAGE_CHARS`

**Files:** `app/workflows/service.py`

**Why:** `_persist_run_failure` truncates `error_message`. The in-session FAILED commit in `_commit_run_failure` also truncates — double-check that the constant is the single source of truth and both paths use it.

**Plan:** Audit both code paths. ~5 minutes.

### A4. Log audit run id consistently on failures

**Files:** `app/workflows/service.py`

**Why:** Today the audit log line only appears when `_persist_run_failure` fires (fresh-session fallback). The in-session FAILED commit doesn't log the run id, which makes triage harder.

**Plan:** Add a single `logger.warning("Marked run FAILED in-session run_id=%s feature=%s", run_id, feature)` after the successful commit in `_commit_run_failure`. ~3 lines.

---

## Tier B — meaningful refactors

### B1. Request idempotency keys *(originally #13)*

**Files:** `app/db/models.py`, `alembic/versions/0003_idempotency.py`, `app/api/dependencies.py`, `app/workflows/service.py`

**Why:** Client retries on transient failures (timeouts, 502s) generate fresh `AIRun` + LLM call + `AISuggestion`. With the 40 RPM ceiling and correctness-first stance, this matters more than performance optimizations.

**Plan:**
- New table:
  ```python
  class IdempotencyRecord(Base):
      key: str  # PK
      feature: str
      response_json: dict
      status_code: int
      created_at: datetime
      expires_at: datetime  # e.g. now + 24h
  ```
- New dependency `idempotency_key(x_idempotency_key: str | None = Header(default=None, alias="X-Idempotency-Key"))`.
- Before `_execute_structured` runs, check `(idempotency_key, feature)` → if present and not expired, return the stored response and short-circuit (no LLM call, no new AIRun).
- After successful `_execute_structured` completion, store the response.
- Periodic cleanup: a scheduled query that deletes expired records (or just rely on the `expires_at` filter in lookups).
- ~200 lines including migration and tests.

### B2. Move PDF/DOCX extraction off the request thread *(originally #9)*

**Files:** `app/retrieval/service.py`, `app/tasks/indexing.py`

**Why:** Big PDFs (multi-MB) block a Starlette thread for seconds. Single-user scale means it rarely hurts, but the workflow already touches attachments.

**Plan:**
- Add a `concurrent.futures.ProcessPoolExecutor(max_workers=2)` on `ServiceRuntime`.
- `AttachmentTextExtractor.extract` becomes async (or callers wrap it in `await asyncio.to_thread(...)` if everything stays sync).
- Add a guard: if `len(content) > MAX_ATTACHMENT_BYTES`, skip extraction and store a warning in metadata instead of OOM'ing on a malicious upload.

### B3. Multi-worker reindex *(originally #10)*

**Files:** `app/events/runner.py`, `app/core/config.py`

**Why:** Today one reindex worker per pod. Already safe to scale (you have `SELECT FOR UPDATE SKIP LOCKED` + the new lease), just not exercised.

**Plan:**
- `reindex_worker_count` setting, default 2.
- `runner.main()` spawns N threads, each running `run_reindex_worker_forever` independently.
- Optional follow-up: replace the 5s `sleep()` polling loop with PostgreSQL `LISTEN/NOTIFY` for instant pickup.

---

## Tier C — nice-to-have hardening

### C1. Bounded executor queue for `/events/index-sync`

**Files:** `app/runtime.py`, `app/api/routes.py`

**Why:** `ThreadPoolExecutor(max_workers=4)` has an unbounded internal queue. A burst of events can pile up indefinitely.

**Plan:**
- Wrap submission in a try/except: if `executor._work_queue.qsize() > MAX_PENDING`, return `503` from the route instead of accepting.
- Or replace with a `queue.Queue(maxsize=N)` + dedicated worker threads pattern.

### C2. Refresh `started_at` at claim time on `ReindexJob`

**Files:** `app/tasks/indexing.py`

**Why:** `started_at` is currently queue time, not work-begin time. Misleading for "how long has this been running?" queries.

**Plan:** In `_claim_next_reindex_job`, after setting `status=RUNNING`, also set `job.started_at = func.now()`. One-line change.

### C3. Test for `_commit_run_failure` and `_persist_run_failure`

**Files:** `tests/test_workflows_failure_persistence.py` (new)

**Why:** No coverage for either failure-audit path. A future refactor could silently regress the audit trail.

**Plan:**
- Construct `WorkflowService` with a session_factory pointing at an in-memory SQLite engine (use `StaticPool` for shared connection).
- Make `_generate_structured_with_fallbacks` raise (monkeypatch the provider).
- Assert one AIRun row exists with `status="FAILED"`.
- Separate test: make the in-session commit fail (closed connection) and assert the fresh-session fallback fires.

### C4. Drop the unused `db: Depends(get_db_session)` from routes

**Files:** `app/api/routes.py`, `app/api/dependencies.py`, `tests/test_api_routes.py`

**Why:** After Wave 2, the workflow no longer holds the request session during the LLM call. The session is still acquired briefly for the AIRun lifecycle, but the routes pass `db` purely as a parameter — nothing else uses it from the route side.

**Plan:** Easy mechanical change once the workflow stops accepting `db`. Probably bundle with a future refactor rather than as its own commit.

### C5. `auto_create_schema` should never run in production

**Files:** `app/core/config.py`, `app/runtime.py`, `setup.md`

**Why:** Currently only documented. Worth a hard guard.

**Plan:**
- Settings validator: raise if `environment == "production"` and `auto_create_schema == True`.
- Update `setup.md` to say "production uses `alembic upgrade head`; never `AUTO_CREATE_SCHEMA=true`".

---

## Deferred indefinitely at current scale

- **Wave 3 full async migration** — only worth it if traffic significantly exceeds 40 concurrent requests, which is gated by NVIDIA's 40 RPM cap anyway.
- **Per-provider rate limiter** — explicitly out of scope.
- **Document chunk-level race + `source_updated_at` TOCTOU fix** — needs `SELECT FOR UPDATE` on `Document` after the upsert, paired with moving the embedding call outside the lock. Higher complexity, low probability at single-user scale.

---

## Suggested grouping for a next session

- **One commit, Tier A:** A1 + A2 + A4 (probably ~50 lines). Ticks off three review items at once.
- **One commit, Tier B1:** Idempotency keys (~200 lines including migration and tests). Standalone.
- **One commit, Tier C1 + C2 + C5:** Smaller hardening bundle.
- **Tier B2, B3, C3, C4:** standalone commits when there's appetite.
