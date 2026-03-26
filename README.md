# NovaTaskAIService

Python AI runtime for NovaTask foundation features. This service is designed to sit behind Spring Boot and handle prompting, provider routing, retrieval, indexing, and semantic search.

See also:

- [project README](/D:/work/pfe/project/README.md)
- [backend README](/D:/work/pfe/project/NovaTaskBackend/README.md)

## Recommended Local Setup

This is the simplest local-dev flow:

- run Spring Boot locally on `http://localhost:8080`
- run only AI infra in Docker: Postgres, Redis, Kafka
- run Ollama locally on your host
- run the Python API locally with `uvicorn`

### 1. Create the local env file

```powershell
Copy-Item .env.example .env
```

For host-local `uvicorn`, make sure `.env` includes these values:

```env
NOVATASK_INTERNAL_BASE_URL=http://localhost:8080
NOVATASK_INTERNAL_API_KEY=change-me
NOVATASK_INTERNAL_SERVICE_NAME=novatask-ai-service
NOVATASK_INBOUND_SERVICE_NAME=novatask-backend
NOVATASK_INBOUND_API_KEY=change-me

OLLAMA_BASE_URL=http://localhost:11434

CHAT_MODEL_FAST=qwen2.5:3b
CHAT_MODEL_REASONING=qwen2.5:3b
EMBEDDING_MODEL=nomic-embed-text

PROVIDER_REQUEST_TIMEOUT_SECONDS=120
AUTO_CREATE_SCHEMA=true
```

`DATABASE_URL`, `REDIS_URL`, and `KAFKA_BOOTSTRAP_SERVERS` are optional for local host runs. If omitted, the app derives them from `AI_POSTGRES_*`, `AI_REDIS_*`, and `AI_KAFKA_*`.

### 2. Make sure port `8081` is free

If you previously started the full AI Docker stack from `docker-compose.yml`, stop the app containers before starting host-local `uvicorn`:

```powershell
docker compose stop ai-api ai-worker ai-events
```

### 3. Start only the local AI infra

```powershell
docker compose -f docker-compose.dev.yml up -d ai-db redis kafka
```

### 4. Make sure Ollama is running locally

Pull the models once if you do not already have them:

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### 5. Create the virtualenv and install dependencies

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
```

### 6. Start the Python API

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8081
```

Optional background processes for indexing and Kafka consumption:

```powershell
celery --app app.tasks.celery_app:celery_app worker --loglevel=INFO
python -m app.events.runner
```

The service can create its schema on boot when `AUTO_CREATE_SCHEMA=true`, including the `pgvector` extension for a fresh local database.

## End-to-End Local Flow

Recommended local flow for the full project:

1. Start backend infra from `NovaTaskBackend/docker-compose.dev.yml`
2. Start AI infra from `NovaTaskAIService/docker-compose.dev.yml`
3. Start Ollama locally
4. Start Spring on `http://localhost:8080`
5. Start this service on `http://localhost:8081`
6. Test through Spring or Postman

## Smoke Test

Once the API is up on `8081`, test it directly first before going through Spring:

```powershell
Invoke-RestMethod -Method Post `
  -Uri 'http://localhost:8081/v1/drafts/project' `
  -Headers @{
    'X-Internal-Service-Name' = 'novatask-backend'
    'X-Internal-Service-Key'  = 'change-me'
  } `
  -ContentType 'application/json' `
  -Body (@{
    requestId = 'test-project-draft-1'
    feature   = 'project-draft'
    actor     = @{
      userId      = '00000000-0000-0000-0000-000000000001'
      email       = 'ai-owner@test.com'
      displayName = 'AI Owner'
      globalRole  = 'OWNER'
    }
    payload = @{
      prompt = 'Create a project plan for rolling out NovaTask AI features'
    }
  } | ConvertTo-Json -Depth 6)
```

Expected result:

- `status` should be `READY`
- `feature` should be `project-draft`
- `provider` should be `ollama`
- `result` should contain a generated project draft

If this direct request works, the Python service is healthy and you can move on to testing through Spring.

## Test Through Spring

The Spring backend exposes the public AI endpoints and forwards requests internally to this service.

Useful Spring-side endpoints:

- `POST /api/ai/projects/draft`
- `POST /api/projects/{projectId}/ai/issues/draft`
- `POST /api/projects/{projectId}/ai/assignment-suggestions`
- `POST /api/projects/{projectId}/ai/sprints/{sprintId}/summary`
- `POST /api/projects/{projectId}/ai/issues/{issueId}/summary`

For collection-based testing, import:

- [NovaTaskBackend/postman/NovaTask.postman_collection.json](/D:/work/pfe/project/NovaTaskBackend/postman/NovaTask.postman_collection.json)
- [NovaTaskBackend/postman/NovaTask.postman_environment.json](/D:/work/pfe/project/NovaTaskBackend/postman/NovaTask.postman_environment.json)

## Included Foundation

- FastAPI app with internal-service auth on all `/v1/**` endpoints
- Shared execution/request-response DTOs aligned to the AI foundation contract
- Ollama chat and embeddings adapters plus optional Groq chat adapter
- Prompt version registry backed by `app/prompts/<feature>/<version>/`
- SQLAlchemy models for `ai_runs`, `ai_suggestions`, `documents`, `document_chunks`, and `reindex_jobs`
- Retrieval/indexing utilities for pgvector-backed semantic search
- Celery tasks and Kafka consumer wiring for event-driven indexing

## Main Routes

- `POST /v1/drafts/project`
- `POST /v1/drafts/issue`
- `POST /v1/assignment/suggest`
- `POST /v1/sprints/summary`
- `POST /v1/intake/triage`
- `POST /v1/issues/summary`
- `GET /v1/search`

These `/v1/**` routes are internal routes. They are protected by internal service headers and are not intended to be called by the browser directly.

## Required Environment

- `NOVATASK_INTERNAL_BASE_URL`
- `NOVATASK_INTERNAL_API_KEY`
- `NOVATASK_INTERNAL_SERVICE_NAME`
- `NOVATASK_INBOUND_SERVICE_NAME`
- `NOVATASK_INBOUND_API_KEY`
- `CHAT_PROVIDER_DEFAULT`
- `EMBEDDING_PROVIDER`
- `CHAT_MODEL_FAST`
- `CHAT_MODEL_REASONING`
- `EMBEDDING_MODEL`
- `OLLAMA_BASE_URL`

Optional:

- `DATABASE_URL`
- `REDIS_URL`
- `KAFKA_BOOTSTRAP_SERVERS`
- `GROQ_API_KEY`
- `GROQ_BASE_URL`
- `KAFKA_TOPIC_DOMAIN_EVENTS`
- `MAX_CHUNK_TOKENS`
- `SEARCH_TOP_K`
- `INTERNAL_REQUEST_TIMEOUT_SECONDS`
- `PROVIDER_REQUEST_TIMEOUT_SECONDS`
- `FEATURE_CHAT_PROVIDERS_JSON`
- `AUTO_CREATE_SCHEMA`
- `VALIDATE_PROVIDER_MODELS_ON_STARTUP`

## Docker Compose

Local compose is available in [docker-compose.yml](/D:/work/pfe/project/NovaTaskAIService/docker-compose.yml). It starts:

- `ai-db` with `pgvector`
- `redis`
- `kafka`
- `ai-api`
- `ai-worker`
- `ai-events`

Quick start:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Notes:

- `NOVATASK_INTERNAL_BASE_URL` defaults to `http://host.docker.internal:8080`, which fits a Spring backend running on your host machine.
- `OLLAMA_BASE_URL` defaults to `http://host.docker.internal:11434`, so Docker expects Ollama to be running locally on your host.
- If `ai-api` is running in Docker, it already owns port `8081`. Stop `ai-api`, `ai-worker`, and `ai-events` before starting host-local `uvicorn`.
- If your Spring backend also runs in Docker, point `NOVATASK_INTERNAL_BASE_URL` to that container/network address instead.
- Pull the models you configured in your local Ollama before using AI routes, for example:

```bash
ollama pull qwen2.5:7b
ollama pull qwen2.5:14b
ollama pull nomic-embed-text
```

## Troubleshooting

### Spring returns `500` but Python logs `200`

This usually means the problem is on the Spring side after the AI service already completed. Check the Spring logs for response mapping or timeout errors.

### Python returns provider errors

If Ollama is down or unreachable, the AI service now returns structured JSON such as:

- `provider_unreachable`
- `provider_timeout`
- `provider_http_error`
- `provider_model_not_found`

Make sure:

- `ollama serve` is running
- `OLLAMA_BASE_URL` points to the correct host
- the configured models were pulled locally

### Changes are not reflected after a fix

Restart `uvicorn` after changing Python code or Jinja prompts. Template and service changes are not applied to an already-running process.
