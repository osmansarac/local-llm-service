"""Local LLM service: a FastAPI layer in front of Ollama.

- POST /generate : full answer in one response
- POST /stream   : token-by-token answer as Server-Sent Events
- GET  /health   : is Ollama reachable, is the model available
- GET  /logs     : last requests from the SQLite log
"""
import asyncio
import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("MODEL", "llama3.2")
DB_PATH = os.getenv("DB_PATH", "logs.db")


# ---------- SQLite logging ----------

def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    con = _connect()
    try:
        con.execute("PRAGMA journal_mode=WAL")  # reads can run while a write is in progress
        con.execute(
            """CREATE TABLE IF NOT EXISTS requests (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   ts TEXT DEFAULT CURRENT_TIMESTAMP,
                   model TEXT,
                   endpoint TEXT,
                   prompt TEXT,
                   response TEXT,
                   latency_ms REAL,
                   output_tokens INTEGER
               )"""
        )
        con.commit()
    finally:
        con.close()


def log_request(endpoint: str, prompt: str, response: str,
                latency_ms: float, output_tokens: Optional[int]) -> None:
    con = _connect()
    try:
        con.execute(
            "INSERT INTO requests (model, endpoint, prompt, response, latency_ms, output_tokens) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (MODEL, endpoint, prompt, response, round(latency_ms, 1), output_tokens),
        )
        con.commit()
    finally:
        con.close()


# ---------- App ----------

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # One shared HTTP client for the whole app (connection pooling).
    app.state.client = httpx.AsyncClient(base_url=OLLAMA_URL, timeout=httpx.Timeout(120.0))
    yield
    await app.state.client.aclose()


app = FastAPI(title="Local LLM Service", lifespan=lifespan)


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    system: Optional[str] = None
    temperature: float = Field(0.7, ge=0.0, le=2.0)


def build_payload(req: ChatRequest, stream: bool) -> dict:
    messages = []
    if req.system:
        messages.append({"role": "system", "content": req.system})
    messages.append({"role": "user", "content": req.prompt})
    return {
        "model": MODEL,
        "messages": messages,
        "stream": stream,
        "options": {"temperature": req.temperature},
    }


@app.post("/generate")
async def generate(req: ChatRequest):
    # async def: the work here is waiting on Ollama over HTTP (I/O), so the event loop stays free.
    start = time.perf_counter()
    try:
        r = await app.state.client.post("/api/chat", json=build_payload(req, stream=False))
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Ollama error: {e}") from e

    data = r.json()
    text = data["message"]["content"]
    tokens = data.get("eval_count")
    latency = (time.perf_counter() - start) * 1000
    # sqlite3 is blocking: run it in a thread so it does not block the event loop.
    await asyncio.to_thread(log_request, "generate", req.prompt, text, latency, tokens)
    return {"model": MODEL, "response": text, "latency_ms": round(latency, 1), "output_tokens": tokens}


@app.post("/stream")
async def stream(req: ChatRequest):
    payload = build_payload(req, stream=True)

    async def events():
        start = time.perf_counter()
        parts: list[str] = []
        tokens = None
        try:
            async with app.state.client.stream("POST", "/api/chat", json=payload) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():  # Ollama streams one JSON object per line
                    if not line:
                        continue
                    chunk = json.loads(line)
                    piece = chunk.get("message", {}).get("content", "")
                    if piece:
                        parts.append(piece)
                        yield f"data: {json.dumps({'token': piece})}\n\n"
                    if chunk.get("done"):
                        tokens = chunk.get("eval_count")
        except httpx.HTTPError as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            return

        latency = (time.perf_counter() - start) * 1000
        await asyncio.to_thread(log_request, "stream", req.prompt, "".join(parts), latency, tokens)
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/health")
async def health():
    try:
        r = await app.state.client.get("/api/tags")
        r.raise_for_status()
    except httpx.HTTPError:
        return {"status": "degraded", "ollama": "unreachable", "model": MODEL}
    names = [m["name"] for m in r.json().get("models", [])]
    available = any(n == MODEL or n.startswith(f"{MODEL}:") for n in names)
    return {"status": "ok" if available else "degraded", "ollama": "ok",
            "model": MODEL, "model_available": available}


@app.get("/logs")
def logs(limit: int = Query(20, ge=1, le=200)):
    # Plain def: FastAPI runs it in a threadpool, so the blocking sqlite call is fine here.
    con = _connect()
    try:
        rows = con.execute(
            "SELECT id, ts, model, endpoint, prompt, latency_ms, output_tokens "
            "FROM requests ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    finally:
        con.close()
    return [dict(row) for row in rows]
