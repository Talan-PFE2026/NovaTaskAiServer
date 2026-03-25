# NovaTaskAIService

Python AI runtime for NovaTask foundation features. This service is designed to sit behind Spring Boot and handle prompting, provider routing, retrieval, indexing, and semantic search.

## Local Dev Setup

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install --upgrade pip
pip install .
```

3. Create your local environment file:

```powershell
Copy-Item .env.example .env
```

4. Update `.env` with your Spring internal auth values and backend URL. At minimum, set:

- `NOVATASK_INTERNAL_BASE_URL`
- `NOVATASK_INTERNAL_API_KEY`
- `NOVATASK_INTERNAL_SERVICE_NAME`

5. Start local infra for development:

```powershell
docker compose -f docker-compose.dev.yml up -d ai-db redis kafka
```

6. Make sure Ollama is running locally, then pull the configured models:

```powershell
ollama pull qwen2.5:7b
ollama pull qwen2.5:14b
ollama pull nomic-embed-text
```

7. Make sure the Spring backend is running and reachable from the values in your `.env`.

## Run

Start the API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8081
```

Optional background processes for indexing/event consumption:

```bash
celery --app app.tasks.celery_app:celery_app worker --loglevel=INFO
python -m app.events.runner
```

The service can create its schema on boot when `AUTO_CREATE_SCHEMA=true`, but the long-term expectation is to use Alembic migrations on top of the included SQLAlchemy metadata. If you only want to exercise request-time API flows first, you can start with just the API process and add the worker/event consumer later.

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
- `POST /v1/sprints/{sprint_id}/summary`
- `POST /v1/intake/{submission_id}/triage`
- `POST /v1/issues/{issue_id}/summary`
- `GET /v1/search`

## Required Environment

- `NOVATASK_INTERNAL_BASE_URL`
- `NOVATASK_INTERNAL_API_KEY`
- `NOVATASK_INTERNAL_SERVICE_NAME`
- `CHAT_PROVIDER_DEFAULT`
- `EMBEDDING_PROVIDER`
- `CHAT_MODEL_FAST`
- `CHAT_MODEL_REASONING`
- `EMBEDDING_MODEL`
- `OLLAMA_BASE_URL`
- `DATABASE_URL`
- `REDIS_URL`
- `KAFKA_BOOTSTRAP_SERVERS`

Optional:

- `GROQ_API_KEY`
- `GROQ_BASE_URL`
- `KAFKA_TOPIC_DOMAIN_EVENTS`
- `MAX_CHUNK_TOKENS`
- `SEARCH_TOP_K`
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
- If your Spring backend also runs in Docker, point `NOVATASK_INTERNAL_BASE_URL` to that container/network address instead.
- Pull the models you configured in your local Ollama before using AI routes, for example:

```bash
ollama pull qwen2.5:7b
ollama pull qwen2.5:14b
ollama pull nomic-embed-text
```
