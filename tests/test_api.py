import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

import api
from answer import citations

FAKE = {
    "answer": "Odpowiedź [art. 5 ust. 2]",
    "query": "pytanie",
    "retrieved": ["art. 5"],
    "context": ["art. 5"],
    "cited": ["art. 5 ust. 2"],
    "not_retrieved": [],
    "input_tokens": 1000,
    "output_tokens": 200,
    "translate_input_tokens": 50,
    "translate_output_tokens": 20,
    "seconds": 1.5,
}


@pytest.fixture
def client(monkeypatch):
    calls = []

    async def fake_answer(question, mode="vector"):
        calls.append((question, mode))
        return FAKE

    # api imported the name, so patch it where /ask looks it up
    monkeypatch.setattr(api, "answer", fake_answer)
    c = TestClient(api.app)
    c.calls = calls
    return c


def test_ask_returns_answer(client):
    r = client.post("/ask", json={"question": "Ile dni urlopu?", "mode": "hybrid"})
    assert r.status_code == 200
    assert r.json() == FAKE
    assert client.calls == [("Ile dni urlopu?", "hybrid")]


def test_ask_default_mode_is_vector(client):
    client.post("/ask", json={"question": "x"})
    assert client.calls == [("x", "vector")]


@pytest.mark.parametrize(
    "body",
    [{"question": "x", "mode": "foo"}, {"mode": "vector"}, {}],
)
def test_ask_rejects_bad_body(client, body):
    r = client.post("/ask", json=body)
    assert r.status_code == 422
    assert client.calls == []


REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(cls, code, headers=None):
    return cls("upstream", response=httpx2.Response(code, headers=headers, request=REQUEST), body=None)


@pytest.mark.parametrize(
    "exc, status, retry_after",
    [
        (status_error(anthropic.RateLimitError, 429, {"retry-after": "42"}), 503, "42"),
        (status_error(anthropic.RateLimitError, 429), 503, "10"),
        (status_error(anthropic.OverloadedError, 529), 503, "10"),
        (status_error(anthropic.APIStatusError, 529), 503, "10"),
        (status_error(anthropic.APIStatusError, 503), 503, "10"),
        (anthropic.APITimeoutError(REQUEST), 504, None),
        (status_error(anthropic.InternalServerError, 500), 502, None),
        (status_error(anthropic.AuthenticationError, 401), 502, None),
        (anthropic.APIConnectionError(request=REQUEST), 502, None),
    ],
)
def test_ask_maps_upstream_errors(monkeypatch, exc, status, retry_after):
    async def failing_answer(question, mode="vector"):
        raise exc

    monkeypatch.setattr(api, "answer", failing_answer)
    r = TestClient(api.app).post("/ask", json={"question": "x"})
    assert r.status_code == status
    assert r.headers.get("retry-after") == retry_after


@pytest.mark.parametrize(
    "text, expected",
    [
        ("bez cytatów", []),
        ("[art. 5]", ["art. 5"]),
        ("[art. 5 ust. 2]", ["art. 5 ust. 2"]),
    ],
)
def test_citations(text, expected):
    assert citations(text) == expected
