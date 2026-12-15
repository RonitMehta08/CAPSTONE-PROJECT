"""Deterministic, extractive responses. No generative service is called."""

import json
import re

from src.common import ROOT
from src.rag import retrieve

MIN_SCORE = 0.20
REFUSAL = "No policy found for this question."
TEMPLATE = (ROOT / "prompts/system_prompt.md").read_text(encoding="utf-8")


def build_prompt(query, chunks, history):
    lines = []
    for chunk in chunks:
        body = chunk["text"].replace("\n", " • ", 1)
        lines.append(f"[{chunk['id']}] {' '.join(body.split())}")
    if not lines:
        lines.append("[INSUFFICIENT]")
    lines.append("[MEMORY] " + json.dumps(history, ensure_ascii=False))
    return TEMPLATE.format(
        query=json.dumps(query, ensure_ascii=False), context="\n".join(lines)
    )


def mock_llm(prompt):
    first = prompt.split("## Context\n", 1)[1].splitlines()[0]
    match = re.fullmatch(r"\[(P\d{2}|MEMORY)\] (.+)", first)
    if not match:
        return REFUSAL
    tag, text = match.groups()
    if text.startswith(f"## {tag} - "):
        # The section title ends at the first line in the original text.
        # build_prompt preserves that boundary using a title separator.
        text = text.split(" • ", 1)[-1]
    return " ".join(text.split()[:78]) + f" [{tag}]"


def answer(query):
    chunks = retrieve(query)
    return mock_llm(
        build_prompt(query, chunks if chunks[0]["score"] >= MIN_SCORE else [], [])
    )
