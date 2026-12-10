import asyncio
import functools
import re
import sys
import time

from anthropic import AsyncAnthropic

from index import ref
from search import chunks, search

PROMPT = """Jesteś asystentem prawnym. Odpowiadasz wyłącznie na podstawie fragmentów ustawy o cudzoziemcach podanych niżej.

Zasady:
- Odpowiedz po rosyjsku, krótko: 2–6 zdań.
- Każde twierdzenie opatrz odwołaniem w nawiasie kwadratowym, dokładnie w formie z nagłówka fragmentu, np. [art. 195 ust. 1].
- Cytuj tylko fragmenty z listy. Nie powołuj się na inne przepisy z pamięci.
- Jeśli fragmenty nie odpowiadają na pytanie, napisz: «В найденных статьях ответа нет» i nic więcej.

Fragmenty:
{context}

Pytanie: {question}"""

PROMPT_V2 = """Jesteś asystentem, który pomaga cudzoziemcowi w Polsce zrozumieć jego sytuację. Odpowiadasz wyłącznie na podstawie fragmentów ustawy o cudzoziemcach podanych niżej.

Jak odpowiadać (po rosyjsku, prostym językiem, jak znajomy, który zna prawo):
1. Pierwsze zdanie: bezpośrednia odpowiedź na pytanie człowieka («Да, можно…», «Нет…», «Зависит от того, …»). Bez wstępów.
2. Potem to, co człowiek ma zrobić lub wiedzieć w praktyce: kroki, terminy, warunki. Krótkie zdania lub lista. Polskie terminy podawaj raz w nawiasie, np. ВНЖ (zezwolenie na pobyt czasowy). Polskich nazw urzędów nie transliteruj cyrylicą: pisz «urząd wojewódzki», nie «ужонд».
3. Jeśli pytanie dotyczy rodzajów lub listy («какие бывают…»), wypisz wszystkie warianty z fragmentów, każdy jednym wierszem: nazwa i dla kogo.
4. Jeśli fragmenty odpowiadają tylko częściowo, na końcu napisz wprost, czego w nich brakuje, i że to trzeba sprawdzić w urzędzie wojewódzkim. Nie zgaduj.
5. Nie przepisuj ustawy: pomiń szczegóły, które nie dotyczą pytania (np. przypadki małoletnich, gdy pytają o dorosłego).

Zasady źródeł:
- Każde twierdzenie opatrz odwołaniem w nawiasie kwadratowym, dokładnie w formie z nagłówka fragmentu, np. [art. 195 ust. 1].
- Cytuj tylko fragmenty z listy. Nie powołuj się na inne przepisy z pamięci.
- Jeśli fragmenty w ogóle nie odpowiadają na pytanie, zacznij od: «В найденных статьях ответа нет» i dodaj jedno zdanie, gdzie tego szukać (np. inna ustawa, urząd), bez podawania faktów z pamięci.

Fragmenty:
{context}

Pytanie: {question}"""

PROMPTS = {"v1": PROMPT, "v2": PROMPT_V2}

TRANSLATE = """Przetłumacz pytanie na język polski, używając terminologii ustawy o cudzoziemcach (np. ПМЖ → zezwolenie na pobyt stały, карта побыту → karta pobytu, Карта поляка → Karta Polaka). Popraw literówki. Zwróć tylko przetłumaczone pytanie, bez komentarzy. Jeśli pytanie jest już po polsku, zwróć je bez zmian.

Pytanie: {question}"""

BRACKET = re.compile(r"\[([^\]]*art\.[^\]]*)\]")
CITE_REF = re.compile(r"art\. (\d+[a-z]*)(?: ust\. (\d+[a-z]*))?")


def citations(text: str) -> list[str]:
    return [f"art. {a}" + (f" ust. {u}" if u else "") for b in BRACKET.findall(text) for a, u in CITE_REF.findall(b)]


ANSWER_MODEL = "claude-sonnet-5-5"
TRANSLATE_MODEL = "claude-haiku-5-5"


@functools.cache
def client() -> AsyncAnthropic:
    return AsyncAnthropic(timeout=30.0, max_retries=2)


Usage = tuple[int, int]


async def ask_claude(prompt: str) -> tuple[str, Usage]:
    msg = await client().messages.create(
        model=ANSWER_MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in msg.content if b.type == "text").strip(), (msg.usage.input_tokens, msg.usage.output_tokens)


async def to_polish(question: str) -> tuple[str, Usage]:
    msg = await client().messages.create(
        model=TRANSLATE_MODEL,
        max_tokens=256,
        thinking={"type": "disabled"},
        messages=[{"role": "user", "content": TRANSLATE.format(question=question)}],
    )
    return "".join(b.text for b in msg.content if b.type == "text").strip(), (msg.usage.input_tokens, msg.usage.output_tokens)


def with_neighbors(found: list[dict]) -> list[dict]:
    # one ustęp often holds half the answer (form vs attachments), so add the ustępy next to it
    all_chunks = chunks()
    pos = {id(c): i for i, c in enumerate(all_chunks)}
    keep = set()
    for c in found:
        i = pos[id(c)]
        keep.add(i)
        for j in (i - 1, i + 1):
            if 0 <= j < len(all_chunks) and all_chunks[j]["art"] == c["art"]:
                keep.add(j)
    return [all_chunks[i] for i in sorted(keep)]


REF = re.compile(r"(?:art\. (\d+[a-z]*)(?: ust\. (\d+[a-z]*))?|(?<!\d )\bust\. (\d+[a-z]*))")
OTHER_ACT = re.compile(r"^[\s\w,–.]{0,80}?\b(ustawy|Kodeksu|rozporządzenia|Umowy|dyrektywy|Konwencji)")
MAX_REFS = 10


def with_references(shown: list[dict]) -> list[dict]:
    # a ustęp like "cudzoziemcowi, o którym mowa w art. 195 ust. 1 pkt 3" is unreadable without the target
    all_chunks = chunks()
    by_ref: dict[tuple, list[int]] = {}
    for i, c in enumerate(all_chunks):
        by_ref.setdefault((c["art"], c["ust"]), []).append(i)
    pos = {id(c): i for i, c in enumerate(all_chunks)}
    keep = {pos[id(c)] for c in shown}
    added = 0
    for c in shown:
        for m in REF.finditer(c["text"]):
            if OTHER_ACT.match(c["text"][m.end():m.end() + 100]):
                continue
            art, ust = (m.group(1), m.group(2)) if m.group(1) else (c["art"], m.group(3))
            new = [i for i in by_ref.get((art, ust), []) if i not in keep]
            if new and added < MAX_REFS:
                keep.update(new)
                added += 1
    return [all_chunks[i] for i in sorted(keep)]


def retrieve(query: str, k: int, mode: str) -> tuple[list[dict], list[dict]]:
    found = search(query, k=k, mode=mode)
    return found, with_references(with_neighbors(found))


async def answer(question: str, k: int = 8, mode: str = "vector", prompt: str = "v2") -> dict:
    start = time.perf_counter()
    query, translate_usage = await to_polish(question)
    found, shown = await asyncio.to_thread(retrieve, query, k, mode)
    context = "\n\n".join(f"[{ref(c)}]\n{c['text']}" for c in shown)
    text, usage = await ask_claude(PROMPTS[prompt].format(context=context, question=question))
    context_refs = [ref(c) for c in shown]
    cited = citations(text)
    return {
        "answer": text,
        "query": query,
        "retrieved": [ref(c) for c in found],
        "context": context_refs,
        "cited": cited,
        "not_retrieved": [c for c in cited if c not in context_refs],
        "input_tokens": usage[0],
        "output_tokens": usage[1],
        "translate_input_tokens": translate_usage[0],
        "translate_output_tokens": translate_usage[1],
        "seconds": round(time.perf_counter() - start, 1),
    }


if __name__ == "__main__":
    r = asyncio.run(answer(sys.argv[1], mode=sys.argv[2] if len(sys.argv) > 2 else "vector"))
    print(r["answer"])
    print("\nзапрос:", r["query"])
    print("найдено:", ", ".join(r["retrieved"]))
    print("+ соседние и по ссылкам:", ", ".join(c for c in r["context"] if c not in r["retrieved"]))
    if r["not_retrieved"]:
        print("⚠ цитаты не из найденного:", ", ".join(r["not_retrieved"]))
