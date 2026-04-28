# NovaTaskAIService

Python AI runtime for NovaTask foundation features. This service is designed to sit behind Spring Boot and handle prompting, provider routing, retrieval, indexing, and semantic search.

See also:

- [project README](/D:/work/pfe/project/README.md)
- [backend README](/D:/work/pfe/project/NovaTaskBackend/README.md)

## Recommended Local Setup

This is the simplest local-dev flow:

- run Spring Boot locally on `http://localhost:8080`
- run only AI infra in Docker: Postgres, Kafka
- run Ollama locally on your host for embeddings
- run the Python API locally with `uvicorn`

### 1. Create the local env file

```powershell
Copy-Item .env.example .env
```

For host-local `uvicorn`, make sure `.env` includes these values for the default Ollama chat setup:

```env
NOVATASK_INTERNAL_BASE_URL=http://localhost:8080
NOVATASK_INTERNAL_API_KEY=change-me
NOVATASK_INTERNAL_SERVICE_NAME=novatask-ai-service
NOVATASK_INBOUND_SERVICE_NAME=novatask-backend
NOVATASK_INBOUND_API_KEY=change-me

OLLAMA_BASE_URL=http://localhost:11434

CHAT_PROVIDER_DEFAULT=ollama
CHAT_MODEL_FAST=qwen3:8b
CHAT_MODEL_REASONING=qwen3:8b
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text

PROVIDER_REQUEST_TIMEOUT_SECONDS=120
AUTO_CREATE_SCHEMA=true
```

For NVIDIA chat with Ollama embeddings, switch only the chat-provider block:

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

For a safer Groq trial, keep `CHAT_PROVIDER_DEFAULT` unchanged and route only selected features:

```env
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_API_KEY=your-groq-key
FEATURE_CHAT_PROVIDERS_JSON={"chat-respond":{"provider":"groq","fast_model":"llama-3.1-8b-instant","reasoning_model":"llama-3.3-70b-versatile"},"project-copilot":{"provider":"groq","fast_model":"llama-3.1-8b-instant","reasoning_model":"llama-3.3-70b-versatile"}}
```

To switch all chat features to Groq, set `CHAT_PROVIDER_DEFAULT=groq` and use the same fast/reasoning model names above.

For Cloudflare Workers AI, use the Cloudflare model id with the `@cf/` prefix:

```env
CLOUDFLARE_WORKERS_AI_BASE_URL=https://api.cloudflare.com/client/v4/accounts
CLOUDFLARE_ACCOUNT_ID=your-cloudflare-account-id
CLOUDFLARE_API_TOKEN=your-workers-ai-token
FEATURE_CHAT_PROVIDERS_JSON={"chat-respond":{"provider":"cloudflare","fast_model":"@cf/meta/llama-4-scout-17b-16e-instruct","reasoning_model":"@cf/meta/llama-4-scout-17b-16e-instruct"},"project-copilot":{"provider":"cloudflare","fast_model":"@cf/meta/llama-4-scout-17b-16e-instruct","reasoning_model":"@cf/meta/llama-4-scout-17b-16e-instruct"}}
```

To switch all chat features to Cloudflare, set `CHAT_PROVIDER_DEFAULT=cloudflare`, `CHAT_MODEL_FAST=@cf/meta/llama-4-scout-17b-16e-instruct`, and `CHAT_MODEL_REASONING=@cf/meta/llama-4-scout-17b-16e-instruct`.

`DATABASE_URL` and `KAFKA_BOOTSTRAP_SERVERS` are optional for local host runs. If omitted, the app derives them from `AI_POSTGRES_*` and `AI_KAFKA_*`.

### 2. Make sure port `8081` is free

If you previously started the full AI Docker stack from `docker-compose.yml`, stop the app containers before starting host-local `uvicorn`:

```powershell
docker compose stop ai-api ai-events
```

### 3. Start only the local AI infra

```powershell
docker compose -f docker-compose.dev.yml up -d ai-db kafka ai-events
```

### 4. Make sure Ollama is running locally for embeddings

Pull the embedding model once if you do not already have it. Pull `qwen3:8b` too only if you are using Ollama for chat:

```powershell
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

The AI events process covers Kafka consumption and DB-backed reindex polling:

```powershell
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
  -Uri 'http://localhost:8081/v1/chat/respond' `
  -Headers @{
    'X-Internal-Service-Name' = 'novatask-backend'
    'X-Internal-Service-Key'  = 'change-me'
  } `
  -ContentType 'application/json' `
  -Body (@{
    requestId = 'test-chat-respond-1'
    feature   = 'chat-respond'
    actor     = @{
      userId      = '00000000-0000-0000-0000-000000000001'
      email       = 'ai-owner@test.com'
      displayName = 'AI Owner'
      globalRole  = 'OWNER'
    }
    payload = @{
      message = 'Create a project plan for rolling out NovaTask AI features'
      conversation = @()
    }
  } | ConvertTo-Json -Depth 6)
```

Expected result:

- `status` should be `READY`
- `feature` should be `chat-respond`
- `provider` should match `CHAT_PROVIDER_DEFAULT`
- `result.reply` should contain a short assistant response
- `result.proposal` should contain a generated project draft when the request asks for planning help

For NVIDIA chat, update `.env` first, restart `uvicorn`, and confirm the direct response shows:

- `provider=nvidia`
- `model=deepseek-ai/deepseek-v3.1-terminus`

For a Groq feature override, confirm the direct response for that feature shows:

- `provider=groq`
- `model=llama-3.1-8b-instant` or `model=llama-3.3-70b-versatile`

For a Cloudflare feature override, confirm the direct response for that feature shows:

- `provider=cloudflare`
- `model=@cf/meta/llama-4-scout-17b-16e-instruct`

If this direct request works, the Python service is healthy and you can move on to testing through Spring.

## Test Through Spring

The Spring backend exposes the public AI endpoints and forwards requests internally to this service.

Useful Spring-side endpoints:

- `POST /api/projects/{projectId}/ai/plans`
- `POST /api/projects/{projectId}/ai/issues/{issueId}/comment-summary` (compatibility alias: `discussion-summary`)
- `GET /api/projects/{projectId}/ai/search`
- `POST /api/projects/{projectId}/ai/search/reindex`

For collection-based testing, import:

- [NovaTaskBackend/postman/NovaTask.postman_collection.json](/D:/work/pfe/project/NovaTaskBackend/postman/NovaTask.postman_collection.json)
- [NovaTaskBackend/postman/NovaTask.postman_environment.json](/D:/work/pfe/project/NovaTaskBackend/postman/NovaTask.postman_environment.json)

## Included Foundation

- FastAPI app with internal-service auth on all `/v1/**` endpoints
- Shared execution/request-response DTOs aligned to the AI foundation contract
- Ollama, NVIDIA, Groq, and Cloudflare Workers AI chat adapters
- Ollama embeddings adapter
- Prompt version registry backed by `app/prompts/<feature>/<version>/`
- SQLAlchemy models for `ai_runs`, `ai_suggestions`, `documents`, `document_chunks`, and `reindex_jobs`
- Retrieval/indexing utilities for pgvector-backed semantic search
- Kafka consumer wiring plus DB-backed reindex polling for event-driven indexing

## Main Routes

- `POST /v1/chat/respond`
- `POST /v1/issues/comment-summary`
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
- `NVIDIA_BASE_URL`
- `NVIDIA_API_KEY` when `CHAT_PROVIDER_DEFAULT=nvidia`
- `GROQ_BASE_URL`
- `GROQ_API_KEY` when `CHAT_PROVIDER_DEFAULT=groq` or a feature override uses Groq
- `CLOUDFLARE_WORKERS_AI_BASE_URL`
- `CLOUDFLARE_ACCOUNT_ID` when `CHAT_PROVIDER_DEFAULT=cloudflare` or a feature override uses Cloudflare
- `CLOUDFLARE_API_TOKEN` when `CHAT_PROVIDER_DEFAULT=cloudflare` or a feature override uses Cloudflare

Optional:

- `DATABASE_URL`
- `KAFKA_BOOTSTRAP_SERVERS`
- `KAFKA_TOPIC_DOMAIN_EVENTS`
- `MAX_CHUNK_TOKENS`
- `SEARCH_TOP_K`
- `INTERNAL_REQUEST_TIMEOUT_SECONDS`
- `PROVIDER_REQUEST_TIMEOUT_SECONDS`
- `AUTO_CREATE_SCHEMA`
- `VALIDATE_PROVIDER_MODELS_ON_STARTUP`

## Docker Compose

Local compose is available in [docker-compose.yml](/D:/work/pfe/project/NovaTaskAIService/docker-compose.yml). It starts:

- `ai-db` with `pgvector`
- `kafka`
- `ai-api`
- `ai-events`

Quick start:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Notes:

- `NOVATASK_INTERNAL_BASE_URL` defaults to `http://host.docker.internal:8080`, which fits a Spring backend running on your host machine.
- `OLLAMA_BASE_URL` defaults to `http://host.docker.internal:11434`, so Docker expects Ollama to be running locally on your host for embeddings.
- `NVIDIA_BASE_URL` defaults to `https://integrate.api.nvidia.com/v1`.
- `GROQ_BASE_URL` defaults to `https://api.groq.com/openai/v1`.
- `CLOUDFLARE_WORKERS_AI_BASE_URL` defaults to `https://api.cloudflare.com/client/v4/accounts`.
- If `ai-api` is running in Docker, it already owns port `8081`. Stop `ai-api` and `ai-events` before starting host-local `uvicorn`.
- If your Spring backend also runs in Docker, point `NOVATASK_INTERNAL_BASE_URL` to that container/network address instead.
- Pull the models you configured in your local Ollama before using AI routes, for example:

```bash
ollama pull nomic-embed-text
```

## Troubleshooting

### Spring returns `500` but Python logs `200`

This usually means the problem is on the Spring side after the AI service already completed. Check the Spring logs for response mapping or timeout errors.

### Python returns provider errors

If Ollama, NVIDIA, Groq, or Cloudflare Workers AI is down or unreachable, the AI service now returns structured JSON such as:

- `provider_unreachable`
- `provider_timeout`
- `provider_http_error`
- `provider_model_not_found`

For Ollama-backed failures, make sure:

- `ollama serve` is running
- `OLLAMA_BASE_URL` points to the correct host
- the configured embedding model was pulled locally

For NVIDIA-backed failures, make sure:

- `NVIDIA_API_KEY` is set correctly
- `CHAT_PROVIDER_DEFAULT=nvidia`
- `CHAT_MODEL_FAST` / `CHAT_MODEL_REASONING` point at a supported NVIDIA model

For Groq-backed failures, make sure:

- `GROQ_API_KEY` is set correctly
- either `CHAT_PROVIDER_DEFAULT=groq` or `FEATURE_CHAT_PROVIDERS_JSON` routes the feature to Groq
- the configured fast/reasoning model names are supported by Groq

For Cloudflare-backed failures, make sure:

- `CLOUDFLARE_ACCOUNT_ID` is set correctly
- `CLOUDFLARE_API_TOKEN` has Workers AI permissions
- either `CHAT_PROVIDER_DEFAULT=cloudflare` or `FEATURE_CHAT_PROVIDERS_JSON` routes the feature to Cloudflare
- the configured model name includes the Cloudflare prefix, for example `@cf/meta/llama-4-scout-17b-16e-instruct`

### Changes are not reflected after a fix

Restart `uvicorn` after changing Python code or Jinja prompts. Template and service changes are not applied to an already-running process.
