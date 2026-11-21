import re
import subprocess
import sys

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

TRANSLATE = """Przetłumacz pytanie na język polski, używając terminologii ustawy o cudzoziemcach (np. ПМЖ → zezwolenie na pobyt stały, карта побыту → karta pobytu, Карта поляка → Karta Polaka). Popraw literówki. Zwróć tylko przetłumaczone pytanie, bez komentarzy. Jeśli pytanie jest już po polsku, zwróć je bez zmian.

Pytanie: {question}"""

CITE = re.compile(r"\[(art\. \d+[a-z]*(?: ust\. \d+[a-z]*)?)\]")


def ask_claude(prompt: str) -> str:
    out = subprocess.run(
        ["claude", "-p", "--output-format", "text"],
        input=prompt,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def to_polish(question: str) -> str:
    return ask_claude(TRANSLATE.format(question=question))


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


def answer(question: str, k: int = 8, mode: str = "vector") -> dict:
    query = to_polish(question)
    found = search(query, k=k, mode=mode)
    shown = with_references(with_neighbors(found))
    context = "\n\n".join(f"[{ref(c)}]\n{c['text']}" for c in shown)
    text = ask_claude(PROMPT.format(context=context, question=question))
    context_refs = [ref(c) for c in shown]
    cited = CITE.findall(text)
    return {
        "answer": text,
        "query": query,
        "retrieved": [ref(c) for c in found],
        "context": context_refs,
        "cited": cited,
        "not_retrieved": [c for c in cited if c not in context_refs],
    }


if __name__ == "__main__":
    r = answer(sys.argv[1], mode=sys.argv[2] if len(sys.argv) > 2 else "vector")
    print(r["answer"])
    print("\nзапрос:", r["query"])
    print("найдено:", ", ".join(r["retrieved"]))
    print("+ соседние и по ссылкам:", ", ".join(c for c in r["context"] if c not in r["retrieved"]))
    if r["not_retrieved"]:
        print("⚠ цитаты не из найденного:", ", ".join(r["not_retrieved"]))
