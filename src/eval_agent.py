import argparse
import asyncio
import json
from pathlib import Path

from agent import build_graph, chat_model, law_tools, run_agent
from eval_answers import QUESTIONS, score

OUT = Path("eval/answers-agent.jsonl")


async def main(limit: int | None) -> None:
    done = {json.loads(l)["id"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
    questions = [json.loads(l) for l in QUESTIONS.read_text().splitlines()][:limit]
    async with law_tools() as tools:
        graph = build_graph(chat_model(), tools)
        for q in questions:
            if q["id"] in done:
                continue
            r = await run_agent(q["ru"], graph)
            row = score(q, r) | {
                "tool_calls": len(r["tool_calls"]), "hit_limit": r["hit_limit"],
                "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"], "seconds": r["seconds"],
            }
            with OUT.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(q["id"], "gold_cited" if row["gold_cited"] else "MISS", f"{row['tool_calls']} calls", f"{r['seconds']} s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    asyncio.run(main(p.parse_args().limit))
