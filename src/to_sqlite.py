import json
import sqlite3
import sys
from pathlib import Path

DB = Path("data/fde.db")
CHUNKS = Path("data/articles.jsonl")
EVAL = Path("eval")
PROMPT_VERSIONS = ("v1", "v2")

SCHEMA = """
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS eval_questions;
DROP TABLE IF EXISTS eval_answers;

CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    art TEXT NOT NULL,
    ust TEXT,
    version INTEGER NOT NULL,
    dzial TEXT,
    rozdzial TEXT,
    text TEXT NOT NULL
);
CREATE INDEX chunks_art ON chunks (art);

CREATE TABLE eval_questions (
    id INTEGER PRIMARY KEY,
    grp TEXT NOT NULL,
    gold TEXT NOT NULL,
    ru TEXT NOT NULL,
    pl TEXT NOT NULL
);

CREATE TABLE eval_answers (
    prompt_version TEXT NOT NULL,
    question_id INTEGER NOT NULL REFERENCES eval_questions (id),
    question TEXT NOT NULL,
    query TEXT NOT NULL,
    answer TEXT NOT NULL,
    gold TEXT NOT NULL,
    cited TEXT NOT NULL,
    cited_outside_context TEXT NOT NULL,
    gold_in_context INTEGER NOT NULL,
    gold_cited INTEGER NOT NULL,
    no_answer INTEGER NOT NULL,
    verdict TEXT,
    verdict_by TEXT,
    PRIMARY KEY (prompt_version, question_id)
);
"""


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def build(db: Path = DB, chunks: Path = CHUNKS, eval_dir: Path = EVAL) -> None:
    con = sqlite3.connect(db)
    with con:
        con.executescript(SCHEMA)
        con.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(i, c["art"], c["ust"], c["version"], c["dzial"], c["rozdzial"], c["text"]) for i, c in enumerate(read_jsonl(chunks))],
        )
        con.executemany(
            "INSERT INTO eval_questions VALUES (?, ?, ?, ?, ?)",
            [(q["id"], q["group"], json.dumps(q["gold"], ensure_ascii=False), q["ru"], q["pl"]) for q in read_jsonl(eval_dir / "questions.jsonl")],
        )
        for v in PROMPT_VERSIONS:
            con.executemany(
                "INSERT INTO eval_answers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        v,
                        a["id"],
                        a["question"],
                        a["query"],
                        a["answer"],
                        json.dumps(a["gold"], ensure_ascii=False),
                        json.dumps(a["cited"], ensure_ascii=False),
                        json.dumps(a["cited_outside_context"], ensure_ascii=False),
                        a["gold_in_context"],
                        a["gold_cited"],
                        a["no_answer"],
                        a.get("verdict"),
                        a.get("verdict_by"),
                    )
                    for a in read_jsonl(eval_dir / f"answers-{v}.jsonl")
                ],
            )
    counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("chunks", "eval_questions", "eval_answers")}
    con.close()
    print(f"{db}: {counts}", file=sys.stderr)


if __name__ == "__main__":
    build()
