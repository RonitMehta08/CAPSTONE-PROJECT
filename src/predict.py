"""One path from cleaned rows to scores, regardless of batch size."""

from functools import cache

import joblib
import pandas as pd

from src.common import DATA, MODELS
from src.features import build_features
from src.risk import design_matrix
from src.segments import FIELDS

RISK_THRESHOLD = 0.2
VERSION = "v2"


@cache
def load_model(version=VERSION):
    if version not in ("v1", "v2"):
        raise ValueError("Expected v1 or v2")
    return joblib.load(MODELS / f"model_{version}.pkl")


@cache
def mapping():
    return pd.read_csv(DATA / "customer_segments.csv").set_index("customer_id").segment


def model_inputs(orders):
    features = build_features(orders)
    features["segment"] = features.customer_id.map(mapping())
    unknown = features.segment.isna()
    if unknown.any():
        bundle = joblib.load(MODELS / "segmenter.pkl")
        values = bundle["scaler"].transform(features.loc[unknown, FIELDS])
        labels = bundle["kmeans"].predict(values)
        features.loc[unknown, "segment"] = [bundle["names"][i] for i in labels]
    x = design_matrix(features)
    return x.loc[:, load_model().feature_names_in_]


def probabilities(orders):
    return load_model().predict_proba(model_inputs(orders))[:, 1]


def explain_one(order_dict):
    """Decompose v2 log odds exactly, grouping each one-hot family together."""
    model = load_model()
    x = model_inputs(pd.DataFrame([order_dict]))
    transformed = model[:-1].transform(x)[0]
    names = model.named_steps["features"].get_feature_names_out()
    terms = {}
    for field, value in zip(names, transformed * model[-1].coef_[0]):
        group = field
        for prefix in ("payment_mode", "segment"):
            if field.startswith(prefix + "_"):
                group = prefix
        terms[group] = terms.get(group, 0.0) + float(value)
    return {
        "intercept": float(model[-1].intercept_[0]),
        "log_odds_contributions": dict(
            sorted(terms.items(), key=lambda pair: -abs(pair[1]))
        ),
    }


def predict_one(order_dict):
    """Return the positive-class probability under v2's training weights."""
    return float(probabilities(pd.DataFrame([order_dict]))[0])


def predict_batch(input_csv, output_csv):
    orders = pd.read_csv(input_csv)
    scores = probabilities(orders)
    orders.assign(probability=scores, flagged=scores >= RISK_THRESHOLD).to_csv(
        output_csv, index=False
    )
    return scores
