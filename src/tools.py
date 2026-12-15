"""Read-only tools. Policy credits and model scores have separate authority."""

import re
from functools import cache

import pandas as pd

from src.common import DATA
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_ID = re.compile(r"ORD[0-9]{6}")
FIELDS = [
    "city",
    "payment_mode",
    "promised_eta_min",
    "actual_delivery_min",
    "order_value_inr",
    "membership_level",
]


@cache
def orders():
    return pd.read_csv(DATA / "orders_clean.csv").set_index("order_id", drop=False)


def lookup(order_id):
    if not isinstance(order_id, str) or not ORDER_ID.fullmatch(order_id):
        return {"error": "Malformed order ID"}
    if order_id not in orders().index:
        return {"error": "Order not found"}
    return orders().loc[order_id].to_dict()


def get_order_details(order_id):
    """Return essential order fields and signed minutes beyond the promise."""
    row = lookup(order_id)
    if "error" in row:
        return row
    return {
        "order_id": order_id,
        **{field: row[field] for field in FIELDS},
        "delay_min": row["actual_delivery_min"] - row["promised_eta_min"],
    }


def credit(delay):
    return 100 if delay >= 60 else 50 if delay >= 30 else 0


def check_delay_compensation(order_id):
    """Compute the inclusive P01 wallet credit in INR without issuing money."""
    row = lookup(order_id)
    if "error" in row:
        return row
    delay = row["actual_delivery_min"] - row["promised_eta_min"]
    return {
        "order_id": order_id,
        "delay_min": delay,
        "amount_inr": credit(delay),
        "policy_id": "P01",
    }


def predict_refund_risk(order_id):
    """Score the cleaned order with v2 for human outreach."""
    row = lookup(order_id)
    if "error" in row:
        return row
    prob = predict_one(row)
    return {
        "probability": prob,
        "score_type": "class_weighted",
        "threshold": RISK_THRESHOLD,
        "flagged": prob >= RISK_THRESHOLD,
    }


def search_policy(query):
    """Return three handbook sections ranked by cosine similarity."""
    return {"results": retrieve(query, k=3)}
