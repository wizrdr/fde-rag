import asyncio
import json
import sys
from pathlib import Path

from answer import answer

QUESTIONS = Path("eval/questions.jsonl")
NO_ANSWER = "В найденных статьях ответа нет"


def score(q: dict, r: dict) -> dict:
    gold = set(q["gold"])
    return {
        "id": q["id"], "question": q["ru"], "gold": q["gold"], "answer": r["answer"],
        "query": r["query"], "cited": r["cited"],
        "gold_in_context": any(c in gold for c in r["context"]),
        "gold_cited": any(c in gold for c in r["cited"]),
        "cited_outside_context": r["not_retrieved"],
        "no_answer": NO_ANSWER in r["answer"],
        "verdict": None,
    }


async def main() -> None:
    version = sys.argv[1] if len(sys.argv) > 1 else "v2"
    OUT = Path(f"eval/answers-{version}.jsonl")
    done = {json.loads(l)["id"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
    for line in QUESTIONS.read_text().splitlines():
        q = json.loads(line)
        if q["id"] in done:
            continue
        r = await answer(q["ru"], prompt=version)
        row = score(q, r) | {k: r[k] for k in ("input_tokens", "output_tokens", "translate_input_tokens", "translate_output_tokens", "seconds")}
        with OUT.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(q["id"], "gold_cited" if row["gold_cited"] else "MISS", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
