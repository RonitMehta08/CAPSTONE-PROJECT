"""Exact search over the twelve handbook sections."""

import json
import re
from functools import cache

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.common import DATA
from src.embeddings import embed

STORE = DATA / "policies.json"


def section_chunks(text):
    starts = list(re.finditer(r"^## (P\d{2}) - ", text, re.MULTILINE))
    chunks = []
    for i, heading in enumerate(starts):
        start = heading.start()
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        body = text[start:end].rstrip()
        chunks.append(
            {"id": heading[1], "text": body, "start": start, "end": start + len(body)}
        )
    return chunks


def fixed_chunks(text, size=200):
    return [
        {
            "id": f"F{i // size + 1:02}",
            "text": text[i : i + size],
            "start": i,
            "end": min(i + size, len(text)),
        }
        for i in range(0, len(text), size)
    ]


def cosine_sim(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def index_chunks(chunks):
    vectors = embed([chunk["text"] for chunk in chunks])
    assert vectors.shape == (len(chunks), 384)
    return [dict(**chunk, vector=vec.tolist()) for chunk, vec in zip(chunks, vectors)]


@cache
def read_store():
    return json.loads(STORE.read_text(encoding="utf-8"))


def rank(vector, store, k):
    hits = [
        {"id": c["id"], "text": c["text"], "score": cosine_sim(vector, c["vector"])}
        for c in store
    ]
    return sorted(hits, key=lambda h: -h["score"])[:k]


def retrieve(query, k=3, store=None):
    return rank(embed([query])[0], read_store() if store is None else store, k)


def keywords(text):
    return set(re.findall(r"[a-z]+", text.lower())) - ENGLISH_STOP_WORDS


def keyword_search(query, chunks, k=3):
    words = keywords(query)
    return sorted(chunks, key=lambda c: -len(words & keywords(c["text"])))[:k]
