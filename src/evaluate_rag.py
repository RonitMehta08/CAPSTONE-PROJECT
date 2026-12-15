"""Build both indexes and score the questions supplied with the handbook."""

import json

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.common import DOCS, RAW, report, table
from src.embeddings import embed
from src.rag import (
    STORE,
    cosine_sim,
    fixed_chunks,
    index_chunks,
    keyword_search,
    keywords,
    rank,
    read_store,
    section_chunks,
)

QUESTIONS = [
    "My food reached after an hour, do I get anything for the wait?",
    "How long until the money is back in my bank account after cancelling?",
    "They forgot to include my raita",
    "The biryani was stone cold and soggy when it arrived",
    "Amount debited from my UPI but the order did not go through",
    "Can I pay by cash for a 3000 rupee order?",
    "I changed my mind right after placing the order, any charge?",
    "Can I use two coupons together?",
    "I got a new SIM and need to update my registered number",
    "The app freezes whenever I open the cart",
    "Do Gold members pay delivery fee on small orders?",
    "Nobody solved my issue for three days, who do I talk to?",
]
OUTSIDE = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def evaluate():
    text = (RAW / "policies.md").read_text(encoding="utf-8")
    sections = index_chunks(section_chunks(text))
    fixed = index_chunks(fixed_chunks(text))
    assert len(sections) == 12
    STORE.write_text(
        json.dumps(sections, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    read_store.cache_clear()
    overlap = {
        f["id"]: [
            s["id"] for s in sections if s["start"] < f["end"] and f["start"] < s["end"]
        ]
        for f in fixed
    }
    pairs = [(s["vector"], f["vector"]) for s in sections for f in fixed]
    error = max(
        abs(cosine_sim(a, b) - cosine_similarity([a], [b])[0, 0]) for a, b in pairs
    )
    assert error < 1e-6
    print(len(fixed), len(pairs), error)
    scores = {"section": [0, 0], "fixed": [0, 0], "keyword": [0, 0]}
    rows, checks, ranks = [], [], []
    for i, query in enumerate(QUESTIONS + OUTSIDE):
        vector = embed([query])[0]
        semantic = rank(vector, sections, 3)
        top = semantic[0]
        print(query, top["id"], top["score"])
        checks.append([query, top["id"], top["score"]])
        if i >= len(QUESTIONS):
            continue
        expected = f"P{i + 1:02}"
        row = [query, expected]
        positions = [expected]
        for method, results in [
            ("section", semantic),
            ("fixed", rank(vector, fixed, 3)),
            ("keyword", keyword_search(query, sections)),
        ]:
            ids = [r["id"] for r in results]
            hits = [expected in overlap.get(key, [key]) for key in ids]
            scores[method][0] += int(hits[0])
            scores[method][1] += int(any(hits))
            positions.append(str(hits.index(True) + 1) if any(hits) else "miss")
            row.append(
                ids[0]
                + (" (" + ", ".join(overlap[ids[0]]) + ")" if method == "fixed" else "")
            )
        rows.append(row)
        ranks.append(positions)
    print(scores, rows)
    cash_query = keywords(QUESTIONS[5])
    matches = {s["id"]: sorted(cash_query & keywords(s["text"])) for s in sections}
    return text, fixed, pairs, error, rows, scores, checks, ranks, matches


def main():
    from src.llm import MIN_SCORE, REFUSAL, answer

    text, fixed, pairs, error, rows, scores, checks, ranks, matches = evaluate()
    examples = []
    for chunk in fixed:
        start = chunk["start"]
        if start and text[start - 1].isalpha() and text[start].isalpha():
            examples.append(
                f"**{chunk['id']}** begins inside a word at offset {start}.\n\n~~~text\n{chunk['text']}\n~~~"
            )
    assert len(examples) >= 3
    summary = [
        [method, *[f"{v}/12 ({v / 12:.2%})" for v in results]]
        for method, results in scores.items()
    ]
    correct = rejected = outside = 0
    for i, (query, top, score) in enumerate(checks):
        response = answer(query)
        refused = response == REFUSAL
        if i < 12:
            correct += response.endswith(f"[P{i + 1:02}]")
            rejected += refused
        else:
            outside += refused
        checks[i].append(response if refused else response.split()[-1])
    assert outside == 3
    report(
        DOCS / "rag_report.md",
        f"""# Can the handbook answer this?

## Chunk boundaries

12 sections retain their titles and IDs. Splitting the same text every 200
characters produces {len(fixed)} chunks. Offsets use LF newlines. These are
three unedited examples.

{chr(10).join(x + chr(10) for x in examples[:3])}
A fragment can separate a number from its condition or splice compensation
into a different rule. Even a retrieval hit can therefore mislead a reader.

## Retrieval

MiniLM vectors have 384 dimensions. Across {len(pairs)} section × fixed vector
pairs the maximum absolute cosine difference from scikit-learn was {error:.8g}.
Each question is embedded once per search. The keyword baseline counts distinct
shared lowercase words after English stop-word removal. Ties keep document order.

{table(pd.DataFrame(summary, columns=["method", "hit@1", "hit@3"]))}

A fixed hit requires any character overlap with the expected section.
Parentheses give the policies touched by the top fixed chunk.

{table(pd.DataFrame(rows, columns=["question", "expected", "section", "fixed", "keyword"]))}

### Where the correct policy first appears

Ranks count from one. A miss means the policy is absent from the first three results.

{table(pd.DataFrame(ranks, columns=["expected", "section", "fixed", "keyword"]))}

### Why the first result went wrong

- P01. “Food” and “hour” attract the food-quality reporting window in both semantic searches. The question omits the promised ETA.
- P02. Keywords match money deducted, missing the link from money back to an approved refund.
- P03. “Forgot” and “raita” imply a missing item without naming that category.
- P05. “UPI” favours refund timelines. “Debited” means deducted here.
- P06. P01 matches “{", ".join(matches["P01"])}” and P06 matches “{", ".join(matches["P06"])}”. The exact-word baseline misses the plural “orders” and the tie goes to the earlier section.
- P08. Coupons and promo codes are synonyms that share no literal token.
- P11. The top fixed chunk emphasises payment and order value, losing the Gold condition.
- P12. “Solved” and “talk to” imply escalation without saying unresolved or senior executive. The section search favours an item problem.

## Abstention audit

The largest outside score was {max(v[2] for v in checks[12:]):.4f} and the smallest
inside score was {min(v[2] for v in checks[:12]):.4f}. A single **MIN_SCORE = {MIN_SCORE:.2f}**
sits between them. All queries below this threshold receive the exact refusal.

{table(pd.DataFrame(checks, columns=["query", "nearest", "cosine", "answer ending or refusal"]), 6)}

Correct policy citations **{correct}/12**. Wrongly refused **{rejected}/12**.
Correct outside refusals **{outside}/3**. This small set informed the threshold,
so the refusal rate needs testing on new topics. A high score does not guarantee
that a selected policy applies.

## Why retrieve the handbook?

1. An editor can change a delay limit in one policy and rebuild the index.
2. The same question can then be checked against the revised clause immediately.
3. A citation lets care staff inspect the source and spot the wrong rule.
4. Fine-tuning for every edit costs time and can preserve an obsolete amount.
5. An explicit score gate makes missing coverage measurable.
6. Refund prediction instead needs labelled outcomes to estimate risk from order features.
7. A handbook describes entitlements and cannot supply that empirical probability.
""",
    )


if __name__ == "__main__":
    main()
