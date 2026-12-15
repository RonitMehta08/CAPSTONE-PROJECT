"""Keep a bounded view without pruning the session's underlying evidence."""

import re
from threading import RLock

from src.embeddings import embed
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150


def tokens(turns):
    return sum(len(turn["text"].split()) for turn in turns)


class Memory:
    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vectors = []
        self.lock = RLock()

    def remember(self, message, order_id=None):
        self.buffer.append({"role": "user", "text": message})
        self.vectors.append((message, embed([message])[0]))
        for key, pattern in (
            ("name", r"\b(?:I am|My name is)\s+([A-Za-z'-]+)"),
            ("city", r"\bfrom\s+([A-Za-z'-]+)"),
        ):
            match = re.search(pattern, message, re.IGNORECASE)
            if match and match[1].lower() not in {
                "waiting",
                "still",
                "the",
                "my",
                "a",
                "very",
            }:
                self.facts[key] = match[1].title()
        if order_id:
            self.facts["order_id"] = order_id

    def reply(self, answer):
        self.buffer.append({"role": "AI", "text": answer})

    def history_for_prompt(self):
        remaining = MAX_CONTEXT_TOKENS
        view = []
        for turn in reversed(self.buffer):
            remaining -= len(turn["text"].split())
            if remaining < 0:
                break
            view.append(turn)
        return view[::-1]

    def recall(self, query, k=2):
        if not self.vectors:
            return []
        vector = embed([query])[0]
        hits = [
            {"turn": i, "text": text, "score": cosine_sim(vector, old)}
            for i, (text, old) in enumerate(self.vectors, 1)
        ]
        return sorted(hits, key=lambda hit: -hit["score"])[:k]
