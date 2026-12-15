"""The same transformations run for a single chat lookup and a CSV."""

import pandas as pd

from src.common import DATA
from src.data import read_orders

NOMINAL = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "North Indian",
        "South Indian",
        "Biryani",
        "Fast Food",
        "Desserts",
        "Chinese",
    ],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}
MEMBERSHIP = {"Basic": 0, "Silver": 1, "Gold": 2}
BANDS = ["short", "medium", "long", "extended"]


def build_features(df):
    out = df.copy()
    date = pd.to_datetime(out.order_date, format="%Y-%m-%d")
    out["order_month"] = date.dt.month
    out["order_dayofweek"] = date.dt.day_of_week
    out["is_weekend"] = out.order_dayofweek >= 5
    out["delay_min"] = out.actual_delivery_min - out.promised_eta_min
    out["delay_ratio"] = out.delay_min / out.promised_eta_min
    out["value_per_item"] = out.order_value_inr / out.items_count
    out["distance_band"] = pd.cut(
        out.delivery_distance_km,
        [0, 3, 6, 10, float("inf")],
        labels=BANDS,
        include_lowest=True,
    )
    out["membership_level_code"] = out.membership_level.map(MEMBERSHIP)
    for field, levels in NOMINAL.items():
        out[field] = pd.Categorical(out[field], categories=levels)
    if out[[*NOMINAL, "distance_band", "membership_level_code"]].isna().any().any():
        raise ValueError("Unknown categorical value or invalid distance")
    return pd.get_dummies(out, columns=list(NOMINAL), dtype=int)


if __name__ == "__main__":
    features = build_features(read_orders(DATA / "orders_clean.csv"))
    print(features.shape, features.distance_band.value_counts())
    features.to_csv(DATA / "orders_features.csv", index=False)
