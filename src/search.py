import re
import sys
from functools import cache

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from index import MODELS, doc_text, emb_path, load_chunks, ref

WORD = re.compile(r"\w+", re.UNICODE)
RRF_K = 60


def tokens(text: str) -> list[str]:
    # crude stemming: Polish inflects word endings, the first 6 letters keep the stem
    return [w[:6] for w in WORD.findall(text.lower()) if len(w) > 1]


@cache
def chunks() -> list[dict]:
    return load_chunks()


@cache
def bm25() -> BM25Okapi:
    return BM25Okapi([tokens(doc_text(c)) for c in chunks()])


@cache
def model(name: str) -> SentenceTransformer:
    m = SentenceTransformer(MODELS[name], device="mps")
    m.max_seq_length = 8192
    return m


@cache
def vectors(name: str) -> np.ndarray:
    return np.load(emb_path(name))


def vector_rank(query: str, name: str) -> list[int]:
    q = model(name).encode(query, normalize_embeddings=True)
    return list(np.argsort(-(vectors(name) @ q)))


def bm25_rank(query: str) -> list[int]:
    return list(np.argsort(-bm25().get_scores(tokens(query))))


def search(query: str, k: int = 8, mode: str = "hybrid", name: str = "bge-m3") -> list[dict]:
    if mode == "vector":
        ids = vector_rank(query, name)[:k]
    elif mode == "bm25":
        ids = bm25_rank(query)[:k]
    else:
        score: dict[int, float] = {}
        for ranking in (vector_rank(query, name), bm25_rank(query)):
            for pos, i in enumerate(ranking[:100]):
                score[i] = score.get(i, 0) + 1 / (RRF_K + pos)
        ids = sorted(score, key=lambda i: score[i], reverse=True)[:k]
    return [chunks()[i] for i in ids]


if __name__ == "__main__":
    mode = sys.argv[2] if len(sys.argv) > 2 else "hybrid"
    for c in search(sys.argv[1], mode=mode):
        print(f"{ref(c):<18} {c['text'][:110]!r}")
