# Local LLM Service

A small, production-style API for running an open-weight LLM locally: **Ollama** serves the model, **FastAPI** adds a clean API with streaming, and every request is logged to **SQLite**.

```
client ──► FastAPI (Uvicorn) ──► Ollama ──► local model (e.g. Llama 3.2)
                │
                └──► SQLite (request log: prompt, latency, tokens)
```

## Why
Running open-weight models locally keeps data on your own machines (privacy, KVKK/GDPR), avoids per-token API costs and works offline.

## Quickstart

**Option 1: local**
```bash
# 1. Install Ollama (https://ollama.com) and pull a model
ollama pull llama3.2

# 2. Run the API (Python 3.9+)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

**Option 2: Docker Compose**
```bash
cp .env.example .env    # then set API_KEY to a long random value
docker compose up -d --build
docker compose exec ollama ollama pull llama3.2
```

Interactive docs: http://localhost:8000/docs

## Endpoints

| Method | Path | What it does |
| --- | --- | --- |
| POST | `/generate` | Full answer in one response, with latency and token count |
| POST | `/stream` | Token-by-token answer as Server-Sent Events |
| GET | `/health` | Checks that Ollama is reachable and the model is available |
| GET | `/logs?limit=20` | Last requests from the SQLite log |

```bash
curl -X POST localhost:8000/generate -H "Content-Type: application/json" \
     -H "X-API-Key: $API_KEY" -d '{"prompt": "Explain KV cache in one sentence."}'

curl -N -X POST localhost:8000/stream -H "Content-Type: application/json" \
     -H "X-API-Key: $API_KEY" -d '{"prompt": "Write a haiku about GPUs.", "temperature": 0.9}'
```

Configuration via environment variables: `OLLAMA_URL` (default `http://localhost:11434`), `MODEL` (default `llama3.2`), `DB_PATH` (default `logs.db`), `API_KEY` (default empty = auth disabled).

## Security
- **API key:** when `API_KEY` is set, `/generate`, `/stream` and `/logs` require an `X-API-Key` header (compared with `secrets.compare_digest` to avoid timing attacks). `/health` stays public for health checks. Without `API_KEY` the service logs a warning and runs open, which is meant for local development only; Docker Compose refuses to start without it.
- **Network exposure:** Uvicorn binds to `127.0.0.1` by default. In Docker Compose the API is published on `127.0.0.1` only and Ollama's port is not published at all, because Ollama has no authentication of its own.
- **Data:** `/logs` stores prompts, which may contain personal data (KVKK/GDPR); the database file is git-ignored.
- **Before exposing it publicly:** Nginx in front for TLS and rate limiting (see roadmap).

## Tests
```bash
pip install -r requirements-dev.txt
pytest -v
```
Ollama is mocked at the HTTP layer (`httpx.MockTransport`), so tests need no running model and finish in under a second. They cover `/generate` + SQLite logging, SSE streaming, `/health`, the 502 path when Ollama fails, and request validation.

## Design notes
- **`async def` + `httpx.AsyncClient`:** the API mostly waits on Ollama over HTTP, so async keeps the event loop free for other requests. One shared client is created in the app's `lifespan` for connection pooling.
- **Streaming:** Ollama streams one JSON object per line; the API re-emits tokens as Server-Sent Events so users see the first token immediately.
- **SQLite logging:** blocking database writes run in a thread (`asyncio.to_thread`); WAL mode lets reads happen during writes. Fine for a single node; PostgreSQL would replace it for many concurrent writers.
- **Model lives in Ollama, not in the API process:** the API can be scaled or restarted without reloading the model.

## Roadmap
- [ ] vLLM backend (OpenAI-compatible API) for higher-throughput GPU serving
- [ ] Nginx reverse proxy (TLS, rate limiting, streaming-friendly buffering)
- [ ] Function calling: let the model query the SQLite log as a tool
- [ ] Quantization benchmark: speed, memory and quality across 4-bit / 8-bit / FP16

## Model license
Llama 3.2 is an **open-weight** model under the Llama 3.2 Community License (free, commercial use allowed, with conditions such as the acceptable use policy and "Built with Llama" attribution); it is not OSI open source. For an Apache-2.0 model, run with `MODEL=mistral`.
