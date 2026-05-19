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

Supported opt-in alternative for Groq chat:

- `GROQ_BASE_URL=https://api.groq.com/openai/v1`
- `GROQ_API_KEY=<your key>`
- recommended feature override: `FEATURE_CHAT_PROVIDERS_JSON={"chat-respond":{"provider":"groq","fast_model":"llama-3.1-8b-instant","reasoning_model":"llama-3.3-70b-versatile"}}`
- optional full switch: `CHAT_PROVIDER_DEFAULT=groq`

Supported opt-in alternative for Cloudflare Workers AI chat:

- `CLOUDFLARE_WORKERS_AI_BASE_URL=https://api.cloudflare.com/client/v4/accounts`
- `CLOUDFLARE_ACCOUNT_ID=<your account id>`
- `CLOUDFLARE_API_TOKEN=<your Workers AI token>`
- recommended feature override: `FEATURE_CHAT_PROVIDERS_JSON={"chat-respond":{"provider":"cloudflare","fast_model":"@cf/meta/llama-4-scout-17b-16e-instruct","reasoning_model":"@cf/meta/llama-4-scout-17b-16e-instruct"}}`
- optional full switch: `CHAT_PROVIDER_DEFAULT=cloudflare`

Important:

- Ollama still needs to be running because embeddings use Ollama even when chat uses NVIDIA, Groq, or Cloudflare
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

Groq feature-override alternative:

```env
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_API_KEY=your-groq-key
FEATURE_CHAT_PROVIDERS_JSON={"chat-respond":{"provider":"groq","fast_model":"llama-3.1-8b-instant","reasoning_model":"llama-3.3-70b-versatile"},"project-copilot":{"provider":"groq","fast_model":"llama-3.1-8b-instant","reasoning_model":"llama-3.3-70b-versatile"}}
```

Cloudflare Workers AI feature-override alternative:

```env
CLOUDFLARE_WORKERS_AI_BASE_URL=https://api.cloudflare.com/client/v4/accounts
CLOUDFLARE_ACCOUNT_ID=your-cloudflare-account-id
CLOUDFLARE_API_TOKEN=your-workers-ai-token
FEATURE_CHAT_PROVIDERS_JSON={"chat-respond":{"provider":"cloudflare","fast_model":"@cf/meta/llama-4-scout-17b-16e-instruct","reasoning_model":"@cf/meta/llama-4-scout-17b-16e-instruct"},"project-copilot":{"provider":"cloudflare","fast_model":"@cf/meta/llama-4-scout-17b-16e-instruct","reasoning_model":"@cf/meta/llama-4-scout-17b-16e-instruct"}}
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

## Notes

- Semantic search is task-ranked only in v1. Inspect `result.results` in the response rather than expecting a generated answer field.
- If you change Python code, restart the local `uvicorn` process.
- If you change worker or Kafka-consumer code, recreate the AI Docker containers.
- If generation endpoints work but semantic search is empty, check Kafka relay and AI event-consumer logs next.
- `AUTO_CREATE_SCHEMA=true` is for local development only. Production uses `alembic upgrade head`; the service refuses to start with `ENVIRONMENT=production` and `AUTO_CREATE_SCHEMA=true`.

## Useful Logs

- AI API: `NovaTaskAIService/uvicorn-local.out.log`
- backend: `NovaTaskBackend/spring-local.out.log`
- Kafka consumer logs:

```powershell
docker logs novataskaiservice-ai-events-1
```
