"""API tests with Ollama mocked at the HTTP layer.

The app's shared httpx.AsyncClient is swapped for one using httpx.MockTransport,
so no Ollama server or model is needed. Our own code (payload building, parsing,
SSE formatting, SQLite logging) still runs for real.
"""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import main


def ollama_mock(models=("llama3.2:latest",), fail=False):
    """Return an httpx handler that imitates the Ollama endpoints the API uses."""

    def handler(request: httpx.Request) -> httpx.Response:
        if fail:
            return httpx.Response(500, json={"error": "boom"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in models]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            if body["stream"]:
                # Ollama streams NDJSON: one JSON object per line.
                lines = [
                    {"message": {"content": "Hel"}, "done": False},
                    {"message": {"content": "lo"}, "done": False},
                    {"message": {"content": ""}, "done": True, "eval_count": 2},
                ]
                return httpx.Response(200, content="\n".join(json.dumps(l) for l in lines))
            return httpx.Response(200, json={"message": {"content": "Hello!"}, "eval_count": 3})
        return httpx.Response(404)

    return handler


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    """Build a TestClient whose Ollama calls go to the given mock handler."""
    monkeypatch.setattr(main, "DB_PATH", str(tmp_path / "test.db"))  # isolated DB per test
    clients = []

    def _make(handler):
        tc = TestClient(main.app)
        tc.__enter__()  # runs lifespan: init_db() + real AsyncClient
        tc.portal.call(main.app.state.client.aclose)  # close the real client before swapping it
        main.app.state.client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://ollama"
        )
        clients.append(tc)
        return tc

    yield _make
    for tc in clients:
        tc.__exit__(None, None, None)


def test_generate_returns_answer_and_logs_it(make_client):
    client = make_client(ollama_mock())
    r = client.post("/generate", json={"prompt": "Hi"})
    assert r.status_code == 200
    data = r.json()
    assert data["response"] == "Hello!"
    assert data["output_tokens"] == 3

    logs = client.get("/logs").json()
    assert len(logs) == 1
    assert logs[0]["endpoint"] == "generate"
    assert logs[0]["prompt"] == "Hi"


def test_stream_emits_sse_tokens_then_done(make_client):
    client = make_client(ollama_mock())
    r = client.post("/stream", json={"prompt": "Hi"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")

    events = [line[len("data: "):] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    tokens = [json.loads(e)["token"] for e in events[:-1]]
    assert "".join(tokens) == "Hello"

    log = client.get("/logs").json()[0]
    assert log["endpoint"] == "stream"
    assert log["output_tokens"] == 2


@pytest.mark.parametrize("models, expected", [
    (("llama3.2:latest",), "ok"),
    (("mistral:latest",), "degraded"),
])
def test_health_reports_model_availability(make_client, models, expected):
    client = make_client(ollama_mock(models=models))
    assert client.get("/health").json()["status"] == expected


def test_generate_returns_502_when_ollama_fails(make_client):
    client = make_client(ollama_mock(fail=True))
    r = client.post("/generate", json={"prompt": "Hi"})
    assert r.status_code == 502


def test_empty_prompt_is_rejected(make_client):
    client = make_client(ollama_mock())
    r = client.post("/generate", json={"prompt": ""})
    assert r.status_code == 422


# ---------- API key auth ----------

@pytest.fixture
def secured(make_client, monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "s3cret")
    return make_client(ollama_mock())


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_protected_endpoints_reject_missing_or_wrong_key(secured, headers):
    assert secured.post("/generate", json={"prompt": "Hi"}, headers=headers).status_code == 401
    assert secured.post("/stream", json={"prompt": "Hi"}, headers=headers).status_code == 401
    assert secured.get("/logs", headers=headers).status_code == 401


def test_correct_key_is_accepted(secured):
    r = secured.post("/generate", json={"prompt": "Hi"}, headers={"X-API-Key": "s3cret"})
    assert r.status_code == 200
    assert secured.get("/logs", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_health_stays_public(secured):
    assert secured.get("/health").status_code == 200
