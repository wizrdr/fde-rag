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
- `src/agent.py`: the same task as a LangGraph agent that calls those MCP tools and decides the steps itself. Before answering, it checks its citations against what the tools returned and rewrites the answer once if one is missing.

## Evaluation

31 questions in `eval/questions.jsonl`, each with the gold paragraph(s) checked against the law text:

- 17 about permanent residence for Karta Polaka holders (`karta-polaka`)
- 7 general ones (`general`)
- 7 broad questions from a real user (`overview`)

### Retrieval: is the gold paragraph in the context? (30 questions with a gold paragraph)

| query | vector | bm25 | hybrid |
|---|---|---|---|
| Russian as asked | 24/30 | 4/30 | 16/30 |
| translated to Polish by Claude | **29/30** | 19/30 | 26/30 |
| Polish, written by hand | 28/30 | 24/30 | 25/30 |

- Translating the question first adds 5 of 30. The machine translation did as well as the hand-written Polish (29 vs 28). Full report with hit@1, hit@8 and MRR: `eval/retrieval.md`.
- Hybrid was worse than plain vectors in every row (hit@1: 10 vs 18 on translated queries). RRF lifts chunks that rank in the middle of both lists above a chunk that is first in only one. The default is `vector`.
- The one miss (#14, a lost residence card): the right paragraph never says "karta pobytu". It says "the document referred to in art. 226 points 1–3 and 5". Neither vectors nor BM25 can find a term that is only present as a cross-reference.

Two fixes came from reading failures, not from metrics. Neighbouring paragraphs fixed a question where the list of required documents sat in the next paragraph. That change broke another answer: the model got `art. 197 ust. 2` without the article it refers to and confidently mixed up two legal grounds. Following references one hop fixed both.

### Answers

- Prompt v1 vs v2 on all 31 questions: the gold paragraph is cited in 29 of the 30 answerable questions with both prompts (#30 is out of scope on purpose), and no answer cites anything outside its context. v1 retold the law. v2 answers the person: a direct answer first, then what to do and under which conditions, then what the law does not cover. The user preferred v2, so it is the default, even though answers got 2.6x longer.
- Out of scope on purpose: citizenship, work permits and local practice live in other acts or on office websites, so the answer says what the act does not cover and where to look.

### Agent vs workflow

Same 31 questions, same Sonnet model, same rules. `src/eval_answers.py` runs the fixed pipeline, `src/eval_agent.py` runs the agent.

| | workflow (`/ask`) | agent (LangGraph + MCP) |
|---|---|---|
| gold paragraph cited (30 answerable) | 29/30 | 29/30 |
| citations outside context | 0 | 1 |
| input tokens | 386k | 743k |
| output tokens | 53k | 41k |
| total time | 424 s | 395 s |
| tool calls | – | 118 (3.8 per question) |

Quality is about the same: each misses a different question, and the agent made one citation error (see below). The agent reads about twice as many input tokens because each tool result goes back into the conversation, so it costs about 1.5x more, assuming output tokens cost 5x input tokens. For a task with a known path (translate, search, expand, answer), the fixed pipeline is the better default. The agent earns its cost only when the path really differs from question to question.

### Errors by type

I read every failed answer from both runs and sorted them by the step that broke.

| type | step | workflow | agent | example |
|---|---|---|---|---|
| The paragraph names the term only through a cross-reference | retrieval | 1 | 0 | #14 lost residence card: art. 232 never says "karta pobytu", only "the document referred to in art. 226" |
| The agent's own queries missed a paragraph the pipeline found | agent search | 0 | 1 | #11 applying from abroad: two keyword queries, art. 196 never came back. The pipeline's full-sentence translation found it |
| Wrong paragraph number in a citation | answer | 0 | 1 | #15: art. 250 was in the context, the agent cited "art. 250 ust. 1", which does not exist |
| A paragraph in the context without the article it refers to | context | 1 before the fix, 0 after | – | `art. 197 ust. 2` without its target: the model mixed up two legal grounds |
| Not an error: a correct refusal for a question outside the act | metric | 1 (+1 partial) | 1 (+1 partial) | #30 citizenship has no gold paragraph, #29 has a citizenship part |

What came out of it:

- Row 4 is where following references one hop came from (see Retrieval above).
- Row 1 is the one case where the agent paid off: it answered #14 correctly after 2 searches and 5 `get_article` calls. No search mode of the pipeline finds that paragraph.
- Row 5 shows the metric undercounts: #30 has no gold paragraph, so "29/31" is really 29 of 30 answerable plus one correct refusal. Next step: score refusals separately.
- Row 3: the agent now checks every citation against the refs the tools returned before it answers. A citation that is not there sends the answer back to the model once, with the bad refs named. In a rerun of all 31 questions (`eval/answers-agent-check.jsonl`) no answer needed the retry: #15 came out right on the first try, so this set does not show the check working on the real model yet. Tests in `tests/test_agent.py` cover it. It costs nothing when the citations are right, because it adds no model call.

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
