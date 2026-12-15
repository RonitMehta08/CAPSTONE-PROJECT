"""Ticket cleaning, term weights and inference."""

import math
import re
from functools import cache

import joblib
import torch
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from torch import nn

from src.common import MODELS
from src.embeddings import embed

STEMMER = PorterStemmer()


def clean_text(s):
    s = s.lower()
    s = re.sub(r"(?:https?://|www\.)\S+", " ", s)
    s = re.sub(r"\b(?:order\s+)?#?ord\d+\b|#ord\d+\b", " ", s)
    s = re.sub(r"[@#]\w+", " ", s)
    return re.findall(r"[a-z]+", s)


def preprocess(s):
    return [
        STEMMER.stem(word) for word in clean_text(s) if word not in ENGLISH_STOP_WORDS
    ]


def tokens(document):
    return document.split() if isinstance(document, str) else document


def tfidf_manual(corpus, doc_index, term):
    words = tokens(corpus[doc_index])
    df = sum(term in tokens(doc) for doc in corpus)
    if not words or not df:
        return 0.0
    return words.count(term) / len(words) * math.log(len(corpus) / df)


def network(classes):
    return nn.Sequential(
        nn.Linear(384, 96), nn.ReLU(), nn.Dropout(0.25), nn.Linear(96, classes)
    )


@cache
def router():
    choice = (MODELS / "router.txt").read_text().strip()
    if choice == "TF-IDF":
        return choice, joblib.load(MODELS / "ticket_tfidf_v1.pkl"), None
    state = torch.load(
        MODELS / "ticket_mlp_v1.pt", map_location="cpu", weights_only=True
    )
    model = network(len(state["labels"]))
    model.load_state_dict(state["weights"])
    return choice, model.eval(), state["labels"]


def classify_ticket(text):
    """Return the selected model's top category and softmax probability."""
    choice, model, labels = router()
    if choice == "TF-IDF":
        scores = model.predict_proba([text])[0]
        return str(model.classes_[scores.argmax()]), float(scores.max())
    with torch.inference_mode():
        vec = torch.from_numpy(embed([" ".join(clean_text(text))]))
        scores = model(vec).softmax(dim=1)[0]
        return labels[int(scores.argmax())], float(scores.max())
