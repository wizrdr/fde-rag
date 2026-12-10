import json
import random
import re

chunks = [json.loads(l) for l in open("data/articles.jsonl")]
raw_repealed: set[str] = set()
by_art: dict[str, list[str]] = {}
for c in chunks:
    if c["ust"]:
        by_art.setdefault(c["art"], []).append(c["ust"])

print("== ustępy с пропуском номера (может быть uchylony или потерянный разрез)")
for art, usts in by_art.items():
    nums = sorted({int(re.findall(r"^\d+", u)[0]) for u in usts})
    gaps = [n for n in range(nums[0], nums[-1] + 1) if n not in nums]
    if gaps:
        print(f"  art. {art}: нет ust. {gaps}")

print("\n== куски, где текст не начинается с номера ustępu")
for c in chunks:
    if c["ust"] and not re.match(rf"(Art\. \S+\. )?{c['ust']}\. ", c["text"]):
        print(f"  art. {c['art']} ust. {c['ust']}: {c['text'][:60]!r}")

print("\n== статьи без ustępów, внутри которых есть строка вида «2. ...» (возможно, не разрезали)")
for c in chunks:
    if c["ust"] is None and re.search(r"\n\d+[a-z]*\.\s+[A-ZĄĆĘŁŃÓŚŹŻ]", c["text"]):
        print(f"  art. {c['art']}")

random.seed(16)
print("\n== выборка на глаз: 10 случайных кусков")
for c in random.sample(chunks, 10):
    print(f"\n--- art. {c['art']} ust. {c['ust']} ({len(c['text'])} симв.)")
    print(c["text"][:400])
