"""Compare two routing models on identical ticket indices."""

import math

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from torch import nn

from src.common import DOCS, MODELS, SEED, report, table
from src.data import read_tickets
from src.embeddings import embed
from src.text import STEMMER, clean_text, network, preprocess, tfidf_manual


def describe(texts):
    corpus = [preprocess(t) for t in texts]
    # Keep original examples intact without publishing clickable dummy URLs.
    examples = texts[~texts.str.contains("https?://", case=False)].head(5)
    samples = pd.DataFrame(
        {"original": examples, "clean": [" ".join(clean_text(t)) for t in examples]}
    )
    rows = []
    for vectorizer in (CountVectorizer, TfidfVectorizer):
        matrix = vectorizer(analyzer=preprocess).fit_transform(texts)
        rows.append(
            [
                vectorizer.__name__,
                matrix.shape[1],
                str(matrix.shape),
                100 * (1 - matrix.nnz / np.prod(matrix.shape)),
            ]
        )
    doc = corpus[0]
    term = "refund"
    freq = sum(term in d for d in corpus)
    top = sorted(
        ((word, tfidf_manual(corpus, 0, word)) for word in set(doc)),
        key=lambda pair: (-pair[1], pair[0]),
    )[:5]
    stems = ", ".join(
        f"{word} → {STEMMER.stem(word)} (lemma {lemma})"
        for word, lemma in [
            ("delivery", "delivery"),
            ("quality", "quality"),
            ("unhygienic", "unhygienic"),
        ]
    )
    return f"""## Cleaning and term weights

{table(samples)}

Lowercase and remove URLs, social tags, order references, punctuation and numbers.
For the sparse models remove English stop words and apply Porter stemming to
merge inflections without downloading a lexical database. It can truncate
useful words. Examples with dictionary lemmas for comparison include {stems}.

{table(pd.DataFrame(rows, columns=["representation", "vocabulary", "shape", "zero %"]))}

The full-corpus matrices above describe sparsity only. The supervised pipeline
refits its vectoriser on the training rows alone.

### Manual TF-IDF for the first ticket

Tokens after preprocessing are **{" ".join(doc)}**.

- TF(refund) = {doc.count(term)} / {len(doc)} = {doc.count(term) / len(doc):.7f}
- IDF(refund) = ln({len(corpus)} / {freq}) = {math.log(len(corpus) / freq):.7f}
- Product = {tfidf_manual(corpus, 0, term):.7f}

{table(pd.DataFrame(top, columns=["term", "manual weight"]), 7)}

These weights use natural logs with no smoothing or vector normalisation.
"""


def train_mlp(texts, labels, train, test, classes):
    vectors = embed([" ".join(clean_text(t)) for t in texts])
    assert vectors.shape[1] == 384
    x = torch.from_numpy(vectors)
    y = torch.tensor(labels, dtype=torch.long)
    torch.manual_seed(SEED)
    net = network(len(classes))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    losses = []
    net.train()
    for epoch in range(1, 101):
        optimizer.zero_grad()
        logits = net(x[train])
        loss = criterion(logits, y[train])
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            losses.append([epoch, loss.item()])
    net.eval()
    with torch.no_grad():
        train_pred = net(x[train]).argmax(1).numpy()
        pred = net(x[test]).argmax(1).numpy()
    torch.save(
        {"labels": classes, "weights": net.state_dict()}, MODELS / "ticket_mlp_v1.pt"
    )
    return (
        pred,
        f1_score(labels[train], train_pred, average="macro"),
        pd.DataFrame(losses, columns=["epoch", "loss"]),
    )


def evaluation(name, truth, pred, classes):
    stats = classification_report(
        truth, pred, target_names=classes, output_dict=True, zero_division=0
    )
    frame = pd.DataFrame(stats).T.loc[[*classes, "macro avg"]]
    frame["support"] = frame["support"].astype(int)
    cm = pd.DataFrame(confusion_matrix(truth, pred), index=classes, columns=classes)
    return (
        frame["f1-score"],
        f"""## {name}

{table(frame.rename_axis("class").reset_index())}

Rows are actual queues and columns are predictions.

{table(cm.rename_axis("actual").reset_index())}
""",
    )


def mistakes(tickets, test, predictions, classes, best):
    # Qualitative annotations for the observed hold-out errors, never model inputs.
    notes = {
        "T0514": "The cancellation clause implies a refund without using that word. The later app crash is explicit.",
        "T0646": "The longer second clause mentions a promised refund and an account, outweighing cold and stale.",
        "T0091": "A stuck tracker sounds like an app fault. The blank screen reinforces that reading.",
        "T0756": "The address request uses application instead of app. Wallet and payment both point to a competing queue.",
        "T0596": "Money has not returned is indirect. Wrong item and forgot the extra side are two strong packing cues.",
    }
    errors = {}
    for model in sorted(predictions, key=lambda name: name != best):
        for idx, label in zip(test, predictions[model]):
            row = tickets.iloc[idx]
            if classes[label] == row.category:
                continue
            errors.setdefault(idx, []).append(f"{model} → {classes[label]}")
    rows = []
    for idx, wrong in list(errors.items())[:5]:
        row = tickets.iloc[idx]
        cause = notes.get(
            row.ticket_id, "Review this changed prediction against both clauses."
        )
        rows.append(
            [
                row.ticket_id,
                "`" + row.ticket_text + "`",
                row.category,
                " / ".join(wrong),
                cause,
            ]
        )
    return table(
        pd.DataFrame(
            rows, columns=["ID", "ticket", "true", "wrong predictions", "likely cause"]
        )
    )


def audit_overlap(texts, train, test, labels, predictions):
    """Characterise repeated templates without modifying the required split."""
    normalised = texts.map(lambda s: " ".join(clean_text(s)))
    seen = normalised.iloc[test].isin(set(normalised.iloc[train])).to_numpy()
    mixed = (
        texts.iloc[test]
        .str.contains(", also ", case=False, regex=False)
        .to_numpy(dtype=bool)
    )
    rows = []
    for name, mask in [
        ("Seen wording", seen),
        ("Unseen wording", ~seen),
        ("Second complaint", mixed),
        ("Single complaint", ~mixed),
    ]:
        rows.append(
            [
                name,
                int(mask.sum()),
                *[
                    int((pred[mask] != labels[test][mask]).sum())
                    for pred in predictions.values()
                ],
            ]
        )
    return table(
        pd.DataFrame(
            rows, columns=["test slice", "tickets", "TF-IDF errors", "MLP errors"]
        )
    )


def main():
    tickets = read_tickets()
    texts = tickets.ticket_text
    classes = sorted(tickets.category.unique().tolist())
    labels = np.array([classes.index(c) for c in tickets.category])
    train, test = train_test_split(
        np.arange(len(texts)), test_size=0.2, stratify=labels, random_state=SEED
    )
    sparse = make_pipeline(
        TfidfVectorizer(analyzer=preprocess),
        LogisticRegression(max_iter=1000, random_state=SEED),
    )
    sparse.fit(texts.iloc[train], tickets.category.iloc[train])
    joblib.dump(sparse, MODELS / "ticket_tfidf_v1.pkl")
    mlp, train_score, losses = train_mlp(texts, labels, train, test, classes)
    predictions = {
        "TF-IDF": np.array(
            [classes.index(p) for p in sparse.predict(texts.iloc[test])]
        ),
        "MLP": mlp,
    }
    comparison = pd.DataFrame()
    sections = []
    for name, pred in predictions.items():
        comparison[name], section = evaluation(name, labels[test], pred, classes)
        sections.append(section)
    best = comparison.loc["macro avg"].idxmax()
    (MODELS / "router.txt").write_text(best + "\n", encoding="utf-8")
    report(
        DOCS / "text_report.md",
        f"""# Six care queues

{table(tickets.category.value_counts().sort_index().rename("tickets").reset_index())}

{describe(texts)}

## Routing comparison

F1 by queue on the same 180 held-out tickets, with a stratified 80/20 split and seed 42.

{table(comparison.rename_axis("queue").reset_index())}

Route with **{best}** for the highest observed macro-F1 (ties favour TF-IDF for latency).
This choice uses the test set as required, so its performance needs independent
confirmation. Template reuse across the split may flatter both systems.

## Does the test set contain familiar wording?

{audit_overlap(texts, train, test, labels, predictions)}

The first pair compares lightly cleaned test strings with the training strings.
Different item names can still share a template. The second pair checks for the
generator's extra complaint marker before cleaning. Each pair covers the same
180 tickets. These are reporting slices only and the router receives the full text.

{chr(10).join(sections)}

## Neural training

Frozen all-MiniLM-L6-v2 produces 384 features per lightly cleaned, unstemmed ticket.
A 384 → 96 → 6 network uses ReLU then 25% dropout to discourage dependence on
individual units. Full-batch Adam uses learning rate 0.01 with cross-entropy
on raw logits and integer labels. Evaluation disables dropout and gradients.

{table(losses, 6)}

Loss falls from {losses.loss.iloc[0]:.5f} at epoch 10 to {losses.loss.iloc[-1]:.5f} at epoch 100,
showing that the network fits the training examples.
Train macro-F1 {train_score:.4f} versus test {comparison.loc["macro avg", "MLP"]:.4f}
suggests some overfitting even with regularisation.

## Error review

{mistakes(tickets, test, predictions, classes, best)}
""",
    )


if __name__ == "__main__":
    main()
