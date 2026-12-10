import json
import re
import sys
from pathlib import Path
from typing import TypedDict

RAW = Path("data/raw/ustawa.txt")
OUT = Path("data/articles.jsonl")

ART = re.compile(r"^Art\. (\d+[a-z]*)\.\s*(.*)")
DZIAL = re.compile(r"^DZIAŁ ([IVXL]+[a-z]*)\s*$")
ROZDZ = re.compile(r"^Rozdział (\d+[a-z]*)\s*$")
PAGE_HEADER = re.compile(r"^Dziennik Ustaw – \d+ – Poz\. 1079\s*$")
FOOTNOTE = re.compile(
    r"^(\d+|[IVXL]+)\)\s+(W brzmieniu|W tym brzmieniu|Wprowadzenie do wyliczenia|Dodan[yae]|Ze zmian|Przez art\.|Uchylon[yae] przez|Utracił|Zmiany|Niniejsza|.*odnośnik)"
)
FOOTNOTE_REF = re.compile(r"(?<=\.)\d{1,3}\)(?=\s)")


class Article(TypedDict):
    art: str
    dzial: str | None
    rozdzial: str | None
    text: list[str]


class Chunk(TypedDict):
    art: str
    ust: str | None
    version: int
    dzial: str | None
    rozdzial: str | None
    text: str


def strip_footnotes(lines: list[str]) -> list[str]:
    # footnotes sit at the page bottom: drop from the first footnote line to the next page header
    out, in_footnotes = [], False
    for line in lines:
        s = line.strip()
        if PAGE_HEADER.match(s):
            in_footnotes = False
            continue
        if FOOTNOTE.match(s):
            in_footnotes = True
        if not in_footnotes and s:
            out.append(FOOTNOTE_REF.sub("", line.rstrip()))
    return out


def main() -> None:
    lines = RAW.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "USTAWA")
    lines = strip_footnotes(lines[start:])

    articles: list[Article] = []
    cur: Article | None = None
    dzial: str | None = None
    rozdzial: str | None = None
    title_next = None
    for line in lines:
        s = line.strip()
        if m := DZIAL.match(s):
            dzial, rozdzial, title_next = m.group(1), None, "dzial"
            continue
        if m := ROZDZ.match(s):
            rozdzial, title_next = m.group(1), "rozdzial"
            continue
        if title_next:
            if title_next == "dzial":
                dzial = f"{dzial} {s}"
            else:
                rozdzial = f"{rozdzial} {s}"
            title_next = None
            continue
        if m := ART.match(s):
            cur = Article(art=m.group(1), dzial=dzial, rozdzial=rozdzial, text=[s])
            articles.append(cur)
            continue
        if cur:
            cur["text"].append(s)

    chunks: list[Chunk] = []
    repealed = 0
    seen: dict[tuple[str, str | None], int] = {}
    for a in articles:
        for ust, body in split_ustepy(a["text"]):
            if UCHYLONY.fullmatch(body):
                repealed += 1
                continue
            # the act prints some provisions twice: current wording, then the pending amendment
            key = (a["art"], ust)
            seen[key] = seen.get(key, 0) + 1
            chunks.append(Chunk(art=a["art"], ust=ust, version=seen[key], dzial=a["dzial"], rozdzial=a["rozdzial"], text=body))

    with OUT.open("w") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    keys = [(c["art"], c["ust"], c["version"]) for c in chunks]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    lengths = sorted(len(c["text"]) for c in chunks)
    print(f"статей: {len(articles)}, кусков: {len(chunks)}, выкинуто uchylonych: {repealed}", file=sys.stderr)
    print(f"длина символов: медиана {lengths[len(lengths)//2]}, макс {lengths[-1]}", file=sys.stderr)
    print(f"дубли: {dupes[:20]}, с двумя редакциями: {sum(c['version'] > 1 for c in chunks)}", file=sys.stderr)


UCHYLONY = re.compile(r"(Art\. \S+\.\s*)?(\d+[a-z]*\.\s*)?\(uchylony\)\s*")
UST = re.compile(r"^(\d+)([a-z]*)\.\s+\S")


def split_ustepy(lines: list[str]) -> list[tuple[str | None, str]]:
    first = re.sub(r"^Art\. \S+\.\s*", "", lines[0])
    m = UST.match(first)
    if not m:
        return [(None, join(lines))]
    parts, cur_num, cur_ust, buf = [], int(m.group(1)), m.group(1) + m.group(2), [lines[0]]
    for line in lines[1:]:
        m = UST.match(line)
        # line wraps can start with a number, so a new ustęp must not go backwards
        if m and int(m.group(1)) >= cur_num:
            parts.append((cur_ust, join(buf)))
            cur_num, cur_ust, buf = int(m.group(1)), m.group(1) + m.group(2), []
        buf.append(line)
    parts.append((cur_ust, join(buf)))
    return parts


def join(lines: list[str]) -> str:
    return re.sub(r"-\n(?=[a-ząćęłńóśźż])", "", "\n".join(lines))


if __name__ == "__main__":
    main()
