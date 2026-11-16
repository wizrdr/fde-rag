import json
import re
import sys
from pathlib import Path

RAW = Path("data/raw/ustawa.txt")
OUT = Path("data/articles.jsonl")

ART = re.compile(r"^Art\. (\d+[a-z]*)\.\s*(.*)")
DZIAL = re.compile(r"^DZIAŁ ([IVXL]+[a-z]*)\s*$")
ROZDZ = re.compile(r"^Rozdział (\d+[a-z]*)\s*$")
PAGE_HEADER = re.compile(r"^Dziennik Ustaw – \d+ – Poz\. 1079\s*$")
FOOTNOTE = re.compile(r"^\d+\)\s+(Niniejsza ustawa|Ze zmianami|Zmiany tekstu)")


def main() -> None:
    lines = RAW.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "USTAWA")
    lines = [l.rstrip() for l in lines[start:] if l.strip() and not PAGE_HEADER.match(l.strip())]

    articles, cur = [], None
    dzial = rozdzial = None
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
            cur = {"art": m.group(1), "dzial": dzial, "rozdzial": rozdzial, "text": [s]}
            articles.append(cur)
            continue
        if cur and not FOOTNOTE.match(s):
            cur["text"].append(s)

    with OUT.open("w") as f:
        for a in articles:
            text = re.sub(r"-\n(?=[a-ząćęłńóśźż])", "", "\n".join(a["text"]))
            a["text"] = text
            a["repealed"] = bool(re.fullmatch(r"Art\. \S+\. \(uchylony\)\s*", text))
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    nums = [a["art"] for a in articles]
    dupes = sorted({n for n in nums if nums.count(n) > 1})
    lengths = sorted(len(a["text"]) for a in articles)
    print(f"статей: {len(articles)}, уникальных номеров: {len(set(nums))}, уchylonych: {sum(a['repealed'] for a in articles)}", file=sys.stderr)
    print(f"длина символов: медиана {lengths[len(lengths)//2]}, макс {lengths[-1]}", file=sys.stderr)
    print(f"дубли номеров: {dupes[:20]}", file=sys.stderr)


if __name__ == "__main__":
    main()
