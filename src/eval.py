import asyncio
import json
from pathlib import Path

from answer import to_polish, with_neighbors, with_references
from index import ref
from search import bm25_rank, chunks, vector_rank

QUESTIONS = Path("eval/questions.jsonl")
TRANSLATIONS = Path("eval/translations.json")
OUT = Path("eval/retrieval.md")
MODES = ("vector", "bm25", "hybrid")
VARIANTS = ("ru", "ru→pl", "pl")
K = 8
RRF_K = 60


def load_questions() -> list[dict]:
    return [json.loads(l) for l in QUESTIONS.read_text().splitlines() if l.strip()]


async def translations(questions: list[dict]) -> dict[str, str]:
    cache = json.loads(TRANSLATIONS.read_text()) if TRANSLATIONS.exists() else {}
    for q in questions:
        if q["ru"] not in cache:
            cache[q["ru"]], _ = await to_polish(q["ru"])
            TRANSLATIONS.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
    return cache


def ranking(query: str, mode: str) -> list[int]:
    if mode == "vector":
        return vector_rank(query, "bge-m3")
    if mode == "bm25":
        return bm25_rank(query)
    score: dict[int, float] = {}
    for r in (vector_rank(query, "bge-m3"), bm25_rank(query)):
        for pos, i in enumerate(r[:100]):
            score[i] = score.get(i, 0) + 1 / (RRF_K + pos)
    return sorted(score, key=lambda i: score[i], reverse=True)


def first_gold_rank(ids: list[int], gold: set[str]) -> int | None:
    all_chunks = chunks()
    for pos, i in enumerate(ids):
        if ref(all_chunks[i]) in gold:
            return pos + 1
    return None


def in_context(ids: list[int], gold: set[str]) -> bool:
    shown = with_references(with_neighbors([chunks()[i] for i in ids[:K]]))
    return any(ref(c) in gold for c in shown)


def main() -> None:
    questions = load_questions()
    tr = asyncio.run(translations(questions))
    questions = [q for q in questions if q["gold"]]
    rows = []
    for q in questions:
        gold = set(q["gold"])
        queries = {"ru": q["ru"], "ru→pl": tr[q["ru"]], "pl": q["pl"]}
        for v in VARIANTS:
            for m in MODES:
                ids = ranking(queries[v], m)
                rows.append({
                    "id": q["id"], "group": q["group"], "variant": v, "mode": m,
                    "rank": first_gold_rank(ids, gold), "ctx": in_context(ids, gold),
                })
        print(q["id"], end=" ", flush=True)
    print()

    lines = [f"# Retrieval eval ({len(questions)} вопросов, bge-m3, top-{K})", "",
             "hit@1 / hit@8 — эталон в топе поиска; ctx — эталон в контексте после соседей и ссылок; MRR по топ-100.", "",
             "| запрос | режим | hit@1 | hit@8 | ctx | MRR |", "|---|---|---|---|---|---|"]
    for v in VARIANTS:
        for m in MODES:
            rs = [r for r in rows if r["variant"] == v and r["mode"] == m]
            n = len(rs)
            h1 = sum(1 for r in rs if r["rank"] == 1)
            h8 = sum(1 for r in rs if r["rank"] and r["rank"] <= K)
            ctx = sum(r["ctx"] for r in rs)
            mrr = sum(1 / r["rank"] for r in rs if r["rank"] and r["rank"] <= 100) / n
            lines.append(f"| {v} | {m} | {h1}/{n} | {h8}/{n} | {ctx}/{n} | {mrr:.2f} |")

    lines += ["", "## Ранг эталона по вопросам", "", "| # | " + " | ".join(f"{v} {m}" for v in VARIANTS for m in MODES) + " |",
              "|---|" + "---|" * (len(VARIANTS) * len(MODES))]
    for q in questions:
        cells = []
        for v in VARIANTS:
            for m in MODES:
                r = next(r for r in rows if r["id"] == q["id"] and r["variant"] == v and r["mode"] == m)
                cells.append((str(r["rank"]) if r["rank"] and r["rank"] <= 100 else "—") + ("" if r["ctx"] else "✗"))
        lines.append(f"| {q['id']} | " + " | ".join(cells) + " |")
    lines += ["", "✗ — эталона нет в контексте ответа. — — дальше топ-100."]
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
