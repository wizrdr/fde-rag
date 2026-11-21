import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS = Path("data/articles.jsonl")
MODELS = {"bge-m3": "BAAI/bge-m3"}


def load_chunks() -> list[dict]:
    return [json.loads(l) for l in CHUNKS.read_text().splitlines()]


def ref(c: dict) -> str:
    return f"art. {c['art']}" + (f" ust. {c['ust']}" if c["ust"] else "")


def doc_text(c: dict) -> str:
    head = " · ".join(x for x in (c["dzial"], c["rozdzial"], ref(c)) if x)
    return f"{head}\n{c['text']}"


def emb_path(name: str) -> Path:
    return Path(f"data/emb_{name}.npy")


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "bge-m3"
    chunks = load_chunks()
    model = SentenceTransformer(MODELS[name], device="mps")
    model.max_seq_length = 8192
    # long chunks first so batches have similar lengths and padding stays small
    order = sorted(range(len(chunks)), key=lambda i: -len(chunks[i]["text"]))
    vecs = model.encode(
        [doc_text(chunks[i]) for i in order],
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    out = np.zeros_like(vecs)
    out[order] = vecs
    np.save(emb_path(name), out)
    print(f"{len(chunks)} chunks → {emb_path(name)} {out.shape}")


if __name__ == "__main__":
    main()
