import json
import sqlite3

import pytest

import mcp_server
from to_sqlite import build

CHUNKS = [
    {"art": "1", "ust": None, "version": 1, "dzial": "I Przepisy ogólne", "rozdzial": None, "text": "Art. 1. Ustawa określa zasady."},
    {"art": "195", "ust": "1", "version": 1, "dzial": "VI", "rozdzial": "1 Zezwolenie", "text": "Art. 195. 1. Zezwolenia na pobyt stały udziela się."},
    {"art": "195", "ust": "2", "version": 1, "dzial": "VI", "rozdzial": "1 Zezwolenie", "text": "2. Drugi ustęp."},
]
QUESTIONS = [{"id": 1, "group": "karta-polaka", "gold": ["art. 195 ust. 1"], "ru": "Вопрос?", "pl": "Pytanie?"}]
ANSWER = {
    "id": 1,
    "question": "Вопрос?",
    "query": "Pytanie?",
    "gold": ["art. 195 ust. 1"],
    "answer": "Ответ [art. 195 ust. 1]",
    "cited": ["art. 195 ust. 1"],
    "cited_outside_context": [],
    "gold_in_context": True,
    "gold_cited": True,
    "no_answer": False,
    "verdict": None,
}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


@pytest.fixture
def db(tmp_path):
    chunks = tmp_path / "articles.jsonl"
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    write_jsonl(chunks, CHUNKS)
    write_jsonl(eval_dir / "questions.jsonl", QUESTIONS)
    write_jsonl(eval_dir / "answers-v1.jsonl", [ANSWER | {"verdict": "ok", "verdict_by": "human"}])
    write_jsonl(eval_dir / "answers-v2.jsonl", [ANSWER])
    path = tmp_path / "fde.db"
    build(path, chunks, eval_dir)
    build(path, chunks, eval_dir)
    return path


def test_build_counts_and_rows(db):
    con = sqlite3.connect(db)
    counts = [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("chunks", "eval_questions", "eval_answers")]
    assert counts == [3, 1, 2]
    assert con.execute("SELECT id, art, ust, text FROM chunks WHERE id = 1").fetchone() == (1, "195", "1", CHUNKS[1]["text"])
    assert con.execute("SELECT verdict, verdict_by, gold_cited FROM eval_answers ORDER BY prompt_version").fetchall() == [
        ("ok", "human", 1),
        (None, None, 1),
    ]


def test_get_article(db, monkeypatch):
    monkeypatch.setattr(mcp_server, "DB", db)
    rows = mcp_server.get_article("195")
    assert [r["ref"] for r in rows] == ["art. 195 ust. 1", "art. 195 ust. 2"]
    assert rows[0]["id"] == 1
    assert mcp_server.get_article("999") == []
