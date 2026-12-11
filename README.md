# fde-rag

Answers questions about Polish immigration law with a citation for every claim. People ask in Russian, the law is in Polish, and every answer points to the exact article and paragraph (`art. 195 ust. 1`) it relies on.

The source is the Act on Foreigners (*ustawa o cudzoziemcach*), consolidated text Dz.U. 2025 poz. 1079, legal status as of 23.07.2025. Later amendments are not included, so answers can lag behind the law in force. This is a learning project, not legal advice.

## How it works

```
question (ru) → translate to Polish (Haiku) → vector search, top 8
             → add neighbouring paragraphs of the same article
             → add paragraphs those ones reference ("art. N ust. M", one hop, up to 10)
             → answer in Russian with [art. N ust. M] citations (Sonnet)
             → flag any citation that was not in the retrieved context
```

- `src/chunk.py`: splits the PDF text into 1,809 chunks, one per paragraph (*ustęp*). Repealed articles and PDF footnotes are removed.
- `src/index.py`: BAAI/bge-m3 embeddings. Its 8,192-token context means long chunks are not cut. The largest one is 21k characters.
- `src/search.py`: `vector`, `bm25` and `hybrid` (reciprocal rank fusion) retrieval.
- `src/answer.py`: the pipeline above, async Anthropic SDK, 30 s timeout, 2 retries.
- `src/api.py`: FastAPI, `POST /ask`. A bad `mode` returns 422 without calling Claude. Upstream 429/503/529 map to 503 with `Retry-After`, a timeout to 504.
- `src/mcp_server.py`: MCP server over stdio with two tools, `search_law` and `get_article`.
- `src/agent.py`: the same task as a LangGraph agent that calls those MCP tools and decides the steps itself.

## Evaluation

31 questions in `eval/questions.jsonl`, each with the gold paragraph(s) checked against the law text:

- 17 about permanent residence for Karta Polaka holders (`karta-polaka`)
- 7 general ones (`general`)
- 7 broad questions from a real user (`overview`)

### Retrieval: is the gold paragraph in the context? (first 24 questions)

| query | vector | bm25 | hybrid |
|---|---|---|---|
| Russian as asked | 19/24 | 1/24 | 11/24 |
| translated to Polish by Claude | **23/24** | 15/24 | 21/24 |
| Polish, written by hand | 22/24 | 20/24 | 20/24 |

- Translating the question first adds 4 of 24. The machine translation did as well as the hand-written Polish.
- Hybrid was worse than plain vectors in every row (hit@1: 8 vs 16 on translated queries). RRF lifts chunks that rank in the middle of both lists above a chunk that is first in only one. The default is `vector`.
- The one miss (#14, a lost residence card): the right paragraph never says "karta pobytu". It says "the document referred to in art. 226 points 1–3 and 5". Neither vectors nor BM25 can find a term that is only present as a cross-reference.

Two fixes came from reading failures, not from metrics. Neighbouring paragraphs fixed a question where the list of required documents sat in the next paragraph. That change broke another answer: the model got `art. 197 ust. 2` without the article it refers to and confidently mixed up two legal grounds. Following references one hop fixed both.

### Answers

- Prompt v1 vs v2 on all 31 questions: the gold paragraph is cited in 29 answers with both prompts, and no answer cites anything outside its context. v1 retold the law. v2 answers the person: a direct answer first, then what to do and under which conditions, then what the law does not cover. The user preferred v2, so it is the default, even though answers got 2.6x longer.
- Out of scope on purpose: citizenship, work permits and local practice live in other acts or on office websites, so the answer says what the act does not cover and where to look.

### Agent vs workflow

Same 31 questions, same Sonnet model, same rules. `src/eval_answers.py` runs the fixed pipeline, `src/eval_agent.py` runs the agent.

| | workflow (`/ask`) | agent (LangGraph + MCP) |
|---|---|---|
| gold paragraph cited | 29/31 | 29/31 |
| citations outside context | 0 | 0 |
| input tokens | 386k | 743k |
| output tokens | 53k | 41k |
| total time | 424 s | 395 s |
| tool calls | – | 118 (3.8 per question) |

Quality is identical. The agent reads about twice as many input tokens because each tool result goes back into the conversation, so it costs about 1.5x more, assuming output tokens cost 5x input tokens. For a task with a known path (translate, search, expand, answer), the fixed pipeline is the better default. The agent earns its cost only when the path really differs from question to question.

## Run it

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
export ANTHROPIC_API_KEY=...

uv run python src/chunk.py          # data/raw/ustawa.txt → data/articles.jsonl (output already committed, skip)
uv run python src/index.py bge-m3   # embeddings → data/emb_bge-m3.npy, ~6 min on an M-series Mac

uv run python src/answer.py "Сколько ждать решения по ПМЖ?"
uv run fastapi dev src/api.py       # POST /ask {"question": "...", "mode": "vector"}

uv run python src/to_sqlite.py      # data/fde.db for the MCP server
claude mcp add fde-rag -- uv run --directory /path/to/fde-rag python src/mcp_server.py
uv run python src/agent.py "Сколько ждать решения по ПМЖ?"

uv run python src/eval.py           # retrieval eval → eval/retrieval.md
uv run python src/eval_answers.py v2
uv run python src/eval_agent.py

uv run pytest
uv run mypy
```

The first request after start takes 5–35 s and up to 2–3 GB of memory while bge-m3 loads.

## Limitations

- The questions and gold paragraphs were written with Claude's help and then checked against the law text. The Polish versions are close to the law's own wording, so the `pl` retrieval numbers are optimistic.
- Answer correctness beyond "the gold paragraph is cited" was judged by hand on a small set, not by an automated grader.
- One act only. Many practical questions need regulations and office guidance that are not in the index.
