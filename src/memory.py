"""Keep a bounded view without pruning the session's underlying evidence."""

import re
from threading import RLock

from src.embeddings import embed
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150
NAME = re.compile(r"\b(?:my name is|i am)\s+([A-Za-z][A-Za-z'-]*)", re.IGNORECASE)
CITY = re.compile(r"\bfrom\s+([A-Za-z][A-Za-z'-]*)", re.IGNORECASE)
NON_NAMES = {
    "waiting",
    "still",
    "the",
    "my",
    "a",
    "very",
    "from",
    "calling",
    "asking",
    "missing",
    "unhappy",
    "late",
    "having",
    "unable",
    "not",
    "trying",
    "looking",
    "worried",
    "disappointed",
    "checking",
}
NON_CITIES = {
    "the",
    "my",
    "a",
    "an",
    "last",
    "this",
    "your",
    "our",
    "yesterday",
    "today",
    "that",
    "me",
    "bank",
    "wallet",
    "account",
    "order",
    "upi",
}


def tokens(turns):
    return sum(len(turn["text"].split()) for turn in turns)


class Memory:
    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vectors = []
        self.lock = RLock()

    def remember(self, message, order_id=None, *, update_facts=True):
        """Retain the full dialogue, including rejected turns, for recall."""
        self.buffer.append({"role": "user", "text": message})
        self.vectors.append((message, embed([message])[0]))
        if update_facts:
            self.update_facts(message, order_id)

    def update_facts(self, message, order_id=None):
        """Commit validated facts separately from the append-only turn log."""
        for key, pattern, stop in (
            ("name", NAME, NON_NAMES),
            ("city", CITY, NON_CITIES),
        ):
            match = pattern.search(message)
            if match and match[1].lower() not in stop:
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
