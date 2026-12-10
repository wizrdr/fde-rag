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
}


@pytest.fixture
def client(monkeypatch):
    calls = []

    def fake_answer(question, mode="vector"):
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
