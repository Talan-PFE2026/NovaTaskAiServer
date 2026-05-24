"""Test bootstrap: seed env vars before any `app.*` import.

`app.main` builds the app at module load time, which calls `get_settings()`
and triggers full pydantic validation. Tests must therefore supply every
required field — and a provider config that doesn't demand real API keys —
before pytest collects any test module that imports `app.main`.

These values are set unconditionally (not `setdefault`) so tests behave
identically in CI and on a developer machine, regardless of any local `.env`.
"""

import os

os.environ["NOVATASK_INTERNAL_BASE_URL"] = "http://test-backend:8080"
os.environ["NOVATASK_INTERNAL_API_KEY"] = "test-internal-key"
os.environ["NOVATASK_INTERNAL_SERVICE_NAME"] = "novatask-ai-test"

os.environ["CHAT_PROVIDER_DEFAULT"] = "ollama"
os.environ["CHAT_MODEL_FAST"] = "test-model"
os.environ["CHAT_MODEL_REASONING"] = "test-model"
os.environ["EMBEDDING_PROVIDER"] = "ollama"
os.environ["EMBEDDING_MODEL"] = "test-embed"

os.environ["FEATURE_CHAT_PROVIDERS_JSON"] = ""
