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


def probabilities(orders):
    features = build_features(orders)
    features["segment"] = features.customer_id.map(mapping())
    unknown = features.segment.isna()
    if unknown.any():
        bundle = joblib.load(MODELS / "segmenter.pkl")
        values = bundle["scaler"].transform(features.loc[unknown, FIELDS])
        labels = bundle["kmeans"].predict(values)
        features.loc[unknown, "segment"] = [bundle["names"][i] for i in labels]
    model = load_model()
    x = design_matrix(features)
    return model.predict_proba(x.loc[:, model.feature_names_in_])[:, 1]


def predict_one(order_dict):
    return float(probabilities(pd.DataFrame([order_dict]))[0])


def predict_batch(input_csv, output_csv):
    orders = pd.read_csv(input_csv)
    scores = probabilities(orders)
    orders.assign(probability=scores, flagged=scores >= RISK_THRESHOLD).to_csv(
        output_csv, index=False
    )
    return scores
