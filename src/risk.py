"""Feature contract shared by fitting and inference."""

import pandas as pd

from src.features import BANDS


def design_matrix(features):
    frame = features.drop(
        columns=[
            "order_id",
            "customer_id",
            "order_date",
            "city",
            "membership_level",
            "refund_requested",
        ],
        errors="ignore",
    ).copy()
    frame["segment"] = pd.Categorical(
        frame.segment, categories=["Big baskets", "Newcomers", "Regulars"]
    )
    frame["distance_band"] = pd.Categorical(frame.distance_band, categories=BANDS)
    return pd.get_dummies(
        frame, columns=["segment", "distance_band"], dtype=int
    ).astype(float)
