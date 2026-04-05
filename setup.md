# NovaTaskAIService Local Dev Setup

This guide explains how to run the AI service locally for development and how to test it with the Spring Boot backend.

## Local Architecture

For local development, the recommended setup is:

- run Spring Boot locally on `http://localhost:8080`
- run the AI HTTP API locally on `http://localhost:8081`
- run AI infra in Docker:
  - pgvector Postgres on `localhost:5434`
  - Kafka on `localhost:9094`
  - Kafka event-consumer container
- run Ollama locally on the host for embeddings, and optionally for chat

This split is important:

- the host-local AI API reads `NovaTaskAIService/.env`
- `docker-compose.dev.yml` also uses the same `.env`, then overrides the few container-only addresses internally

For Postman testing, use the single shared collection that lives in the backend repo:

- `NovaTaskBackend/postman/NovaTask.postman_collection.json`
- `NovaTaskBackend/postman/NovaTask.postman_environment.json`

## Files You Need

### `NovaTaskAIService/.env`

Used by the host-local AI API process.

This file should use host-local addresses such as:

- `NOVATASK_INTERNAL_BASE_URL=http://localhost:8080`
- `OLLAMA_BASE_URL=http://localhost:11434`
- `DATABASE_URL=postgresql+psycopg://novatask:novatask@localhost:5434/novatask_ai`
- `KAFKA_BOOTSTRAP_SERVERS=localhost:9094`

Current default local model setup in this repo:

- `CHAT_PROVIDER_DEFAULT=ollama`
- `EMBEDDING_PROVIDER=ollama`
- `CHAT_MODEL_FAST=qwen3:8b`
- `CHAT_MODEL_REASONING=qwen3:8b`
- `EMBEDDING_MODEL=nomic-embed-text`

Supported alternative for NVIDIA chat:

- `CHAT_PROVIDER_DEFAULT=nvidia`
- `CHAT_MODEL_FAST=deepseek-ai/deepseek-v3.1-terminus`
- `CHAT_MODEL_REASONING=deepseek-ai/deepseek-v3.1-terminus`
- `NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1`
- `NVIDIA_API_KEY=<your key>`
- `EMBEDDING_PROVIDER=ollama`
- `EMBEDDING_MODEL=nomic-embed-text`

Important:

- Ollama still needs to be running because embeddings use Ollama even when chat uses NVIDIA
- `docker-compose.dev.yml` reuses the same `.env` for shared settings like models, keys, and timeouts
- the compose file overrides container-only values such as:
- `NOVATASK_INTERNAL_BASE_URL=http://host.docker.internal:8080`
- `OLLAMA_BASE_URL=http://host.docker.internal:11434`
- `DATABASE_URL` to point at `ai-db`
- `KAFKA_BOOTSTRAP_SERVERS` to point at `kafka:9092`

### `NovaTaskBackend/.env`

For backend integration, make sure the backend local env has:

```env
AI_SERVICE_BASE_URL=http://localhost:8081
AI_SERVICE_STUB_ENABLED=false
AI_OUTBOX_RELAY_ENABLED=true
AI_KAFKA_BOOTSTRAP_SERVERS=localhost:9094
AI_KAFKA_TOPIC_DOMAIN_EVENTS=novatask.domain-events.v1
AI_SERVICE_API_KEY=change-me
AI_INTERNAL_SERVICE_KEY=change-me
```

The backend and AI service internal keys must match:

- backend `AI_SERVICE_API_KEY`
- backend `AI_INTERNAL_SERVICE_KEY`
- AI `NOVATASK_INTERNAL_API_KEY`
- AI `NOVATASK_INBOUND_API_KEY`

This guide assumes IntelliJ loads `NovaTaskBackend/.env` automatically for the Spring Boot run configuration, so you do not need to export backend env vars manually in the terminal.

## 1. Prepare the AI Env

Create `.env` if it does not exist:

```powershell
cd D:\work\pfe\project\NovaTaskAIService
Copy-Item .env.example .env
```

Recommended host-local `.env` shape for Ollama chat:

```env
AI_POSTGRES_DB=novatask_ai
AI_POSTGRES_USER=novatask
AI_POSTGRES_PASSWORD=novatask
AI_POSTGRES_PORT=5434
AI_POSTGRES_HOST=localhost

AI_KAFKA_EXTERNAL_PORT=9094
AI_KAFKA_HOST=localhost
AI_API_PORT=8081
LOG_LEVEL=INFO

NOVATASK_INTERNAL_BASE_URL=http://localhost:8080
NOVATASK_INTERNAL_API_KEY=change-me
NOVATASK_INTERNAL_SERVICE_NAME=novatask-ai-service
NOVATASK_INBOUND_SERVICE_NAME=novatask-backend
NOVATASK_INBOUND_API_KEY=change-me
OLLAMA_BASE_URL=http://localhost:11434

DATABASE_URL=postgresql+psycopg://novatask:novatask@localhost:5434/novatask_ai
KAFKA_BOOTSTRAP_SERVERS=localhost:9094

CHAT_PROVIDER_DEFAULT=ollama
EMBEDDING_PROVIDER=ollama
CHAT_MODEL_FAST=qwen3:8b
CHAT_MODEL_REASONING=qwen3:8b
EMBEDDING_MODEL=nomic-embed-text
KAFKA_TOPIC_DOMAIN_EVENTS=novatask.domain-events.v1
MAX_CHUNK_TOKENS=512
SEARCH_TOP_K=8
AUTO_CREATE_SCHEMA=true
```

NVIDIA chat alternative:

```env
CHAT_PROVIDER_DEFAULT=nvidia
CHAT_MODEL_FAST=deepseek-ai/deepseek-v3.1-terminus
CHAT_MODEL_REASONING=deepseek-ai/deepseek-v3.1-terminus
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_API_KEY=your-nvidia-key
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
OLLAMA_BASE_URL=http://localhost:11434
```

## 2. Install Python Dependencies

If the virtual environment is not ready:

```powershell
cd D:\work\pfe\project\NovaTaskAIService
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
```

## 3. Start Backend Infra

```powershell
cd D:\work\pfe\project\NovaTaskBackend
docker compose -f docker-compose.dev.yml up -d
```

This starts:

- backend Postgres
- MinIO

## 4. Start AI Infra and Background Indexing Containers

```powershell
cd D:\work\pfe\project\NovaTaskAIService
docker compose -f docker-compose.dev.yml up -d
```

This starts:

- `ai-db`
- `kafka`
- `ai-events`

## 5. Start Ollama

Ollama is required for embeddings in all supported setups.

Pull the embedding model if needed. Pull `qwen3:8b` too only if you are using Ollama for chat:

```powershell
ollama pull nomic-embed-text
```

Then start Ollama:

```powershell
ollama serve
```

## 6. Start the Backend Locally

Start `NovaTaskBackend` from IntelliJ with the `dev` profile.

This guide assumes your IntelliJ run configuration already loads `NovaTaskBackend/.env` automatically. With that in place, the backend should come up on `http://localhost:8080` and use:

- `AI_SERVICE_BASE_URL=http://localhost:8081`
- `AI_SERVICE_STUB_ENABLED=false`
- `AI_OUTBOX_RELAY_ENABLED=true`
- `AI_KAFKA_BOOTSTRAP_SERVERS=localhost:9094`

## 7. Start the AI API Locally

```powershell
cd D:\work\pfe\project\NovaTaskAIService
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8081
```

## 8. Health Checks

Check that both services are reachable:

- backend docs: `http://localhost:8080/v3/api-docs`
- AI docs: `http://localhost:8081/docs`

## 9. Test with Postman

Import these files into Postman:

- `D:\work\pfe\project\NovaTaskBackend\postman\NovaTask.postman_collection.json`
- `D:\work\pfe\project\NovaTaskBackend\postman\NovaTask.postman_environment.json`

Use the `NovaTask Local` environment for both:

- the public Spring workflow
- the direct internal AI-service debug requests under `AI > AI Service (Internal)`

The default values already target the seeded `Atlas Commerce Platform` data by name.
The shared Postman environment now includes dedicated chat variables:

- `chat_session_id`
- `ai_chat_session_title`
- `ai_clarify_message`
- `ai_chat_message`
- `ai_full_plan_message`
- `ai_chat_current_draft_json`

`ai_chat_message` now defaults to a fast sprint-scoped prompt so the public Spring flow works within the backend timeout more reliably.
Use `ai_full_plan_message` when you explicitly want to test the slower full-plan path.
If you switch chat to NVIDIA, restart the AI API after updating `NovaTaskAIService/.env`.

### Spring end-to-end flow

Run these requests in order from the backend collection:

1. `Auth > Login`
2. `AI > Load Seeded Reference Context`
3. `AI > Create Chat Session`
4. `AI > Send Chat Message`
5. `AI > Get Chat Session` if you want to inspect the saved transcript and merged draft
6. `AI > Update Chat Draft` if you want to patch the current draft manually
7. `AI > Approve Chat Session`
8. `AI > Apply Chat Session`
9. `AI > Comment Summary`
10. `AI > Semantic Search Reindex`
11. wait a few seconds
12. `AI > Semantic Search`

Recommended seeded-message examples:

- sprint-only: `Create a sprint for refund operations next week`
- epic-only: `Create an epic for refund queue dashboard reliability`
- full plan: `{{ai_full_plan_message}}`

What you should see:

- `Load Seeded Reference Context`: HTTP `200 OK` and Postman should populate `project_id`, `epic_id`, `sprint_id`, and `issue_id`
- `Create Chat Session`: HTTP `201 Created` and Postman should store `chat_session_id`
- `Send Chat Message`: HTTP `200 OK`; clarification turns return `proposal=null`, while draftable turns populate `ai_chat_current_draft_json` and `ai_plan_draft_json`
- `Get Chat Session`: HTTP `200 OK` with saved messages, revisions, and `currentDraft`
- `Update Chat Draft`: HTTP `200 OK` and the returned session should reflect the patched draft
- `Approve Chat Session`: HTTP `200 OK` and the returned session status should be `APPROVED`
- `Apply Chat Session`: HTTP `200 OK` and the returned session should include an `APPLIED` or `FAILED` apply run
- `Comment Summary`: HTTP `200 OK`, `status=READY`, and a summary for the seeded refund dashboard issue
- direct AI smoke with NVIDIA should show `provider=nvidia` and `model=deepseek-ai/deepseek-v3.1-terminus`
- `Semantic Search Reindex`: HTTP `202 Accepted`
- `Semantic Search`: HTTP `200 OK`, `status=READY`, and ranked results for `refund queue dashboard`

### Direct AI-service flow

Run these requests in order from the same shared collection:

1. `Auth > Login`
2. `AI > Load Seeded Reference Context`
3. `AI > AI Service (Internal) > Chat Respond - Clarify`
4. `AI > AI Service (Internal) > Chat Respond - Scoped Draft`
5. `AI > AI Service (Internal) > Chat Respond - Revise Current Draft`
6. `AI > AI Service (Internal) > Comment Summary`
7. `AI > AI Service (Internal) > Semantic Search`
8. `AI > AI Service (Internal) > Semantic Search Reindex`

What you should see:

- `Chat Respond - Clarify`: HTTP `200 OK`, `intent=CLARIFY_REQUIREMENTS`, and `proposal=null`
- `Chat Respond - Scoped Draft`: HTTP `200 OK` and `result.proposal` populated when the prompt is draftable
- `Chat Respond - Revise Current Draft`: HTTP `200 OK` and the stored draft JSON should update from `ai_chat_current_draft_json`
- `Comment Summary`: HTTP `200 OK` with `feature=comment-summary`
- `Semantic Search`: HTTP `200 OK` with ranked semantic results from the pgvector index
- `Semantic Search Reindex`: HTTP `202 Accepted`

If you changed `NOVATASK_INBOUND_API_KEY` away from `change-me`, update `internal_service_key` in the shared Postman environment to match.
If you want to run the full-plan prompt through the public Spring API, you may need to increase `AI_SERVICE_TIMEOUT_MS` in `NovaTaskBackend/.env` above `60000` and restart the backend.

## Notes

- Semantic search is task-ranked only in v1. Inspect `result.results` in the response rather than expecting a generated answer field.
- If you change Python code, restart the local `uvicorn` process.
- If you change worker or Kafka-consumer code, recreate the AI Docker containers.
- If generation endpoints work but semantic search is empty, check Kafka relay and AI event-consumer logs next.

## Useful Logs

- AI API: `NovaTaskAIService/uvicorn-local.out.log`
- backend: `NovaTaskBackend/spring-local.out.log`
- Kafka consumer logs:

```powershell
docker logs novataskaiservice-ai-events-1
```
