"""Bounded local traffic checks and a replay on the training population."""

import json
from collections import Counter
from math import exp
from threading import Lock

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.common import DATA, DOCS, RAW, SEED, report, table
from src.predict import RISK_THRESHOLD, explain_one, predict_one, probabilities

REFERENCE = DATA / "monitor_reference.json"
WINDOW = 100
LIMITS = {"delay_p90_min": 10, "flag_share": 0.08, "max_queue_shift": 0.08}


class Monitor:
    """Check disjoint windows. Store only signed delays, flags and queue counts."""

    def __init__(self, reference):
        self.reference = reference
        self.lock = Lock()
        self.delays = []
        self.flags = 0
        self.queues = Counter()
        self.completed = {"risk": 0, "triage": 0}
        self.latest = {}
        self.streak = dict.fromkeys(LIMITS, 0)

    def check(self, name, value):
        self.latest[name] = round(float(value), 5)
        gap = abs(value - self.reference[name])
        self.streak[name] = self.streak[name] + 1 if gap > LIMITS[name] else 0

    def order(self, delay, flagged):
        with self.lock:
            self.delays.append(delay)
            self.flags += int(flagged)
            if len(self.delays) == WINDOW:
                self.check("delay_p90_min", np.percentile(self.delays, 90))
                self.check("flag_share", self.flags / WINDOW)
                self.completed["risk"] += 1
                self.delays.clear()
                self.flags = 0

    def ticket(self, category):
        with self.lock:
            self.queues[category] += 1
            if self.queues.total() == WINDOW:
                shift = max(
                    abs(self.queues[k] / WINDOW - share)
                    for k, share in self.reference["queue_shares"].items()
                )
                self.check("max_queue_shift", shift)
                self.completed["triage"] += 1
                self.queues.clear()

    def snapshot(self):
        with self.lock:
            return {
                "window_size": WINDOW,
                "completed": self.completed.copy(),
                "latest": self.latest.copy(),
                "alerts": [key for key, count in self.streak.items() if count >= 2],
            }


def main():
    orders = pd.read_csv(DATA / "orders_clean.csv")
    train, _ = train_test_split(
        orders, stratify=orders.refund_requested, random_state=SEED, test_size=0.2
    )
    tickets = pd.read_csv(RAW / "tickets.csv")
    labels, _ = train_test_split(
        tickets.category, stratify=tickets.category, random_state=SEED, test_size=0.2
    )
    delays = train.actual_delivery_min - train.promised_eta_min
    flags = probabilities(train) >= RISK_THRESHOLD
    reference = {
        "delay_p90_min": float(delays.quantile(0.9)),
        "flag_share": float(flags.mean()),
        "max_queue_shift": 0,
        "queue_shares": labels.value_counts(normalize=True).sort_index().to_dict(),
    }
    REFERENCE.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    monitor = Monitor(reference)
    for delay, flag in zip(delays, flags):
        monitor.order(delay, flag)
    for label in labels:
        monitor.ticket(label)
    replay = monitor.snapshot()

    case = (
        orders.set_index("order_id", drop=False)
        .loc["ORD000266"]
        .drop("refund_requested")
        .to_dict()
    )
    parts = explain_one(case)
    terms = parts["log_odds_contributions"]
    score = predict_one(case)
    logit = parts["intercept"] + sum(terms.values())
    assert abs(1 / (1 + exp(-logit)) - score) < 1e-12
    report(
        DOCS / "monitoring.md",
        f"""# Local monitoring and score explanation

## Live checks

Every successful POST to /predict-risk contributes a delay and a flag.
Each successful /triage call contributes one predicted queue. GET /health
returns the last complete windows and active alerts. No request text,
order ID or customer ID is stored by the monitor.

| Signal | Training reference | Alert after two consecutive windows |
|---|---:|---|
| 90th percentile of signed delay | {reference["delay_p90_min"]:.2f} min | Absolute shift above 10 minutes |
| Share flagged at {RISK_THRESHOLD} | {reference["flag_share"]:.3%} | Absolute shift above 8 percentage points |
| Largest queue share change | {max(reference["queue_shares"].values()):.3%} per queue | Absolute shift above 8 percentage points |

Windows contain {WINDOW} calls per endpoint and do not overlap. Alerts clear
on the next normal window. A restart resets all counters. Training references
use {len(train)} orders and {len(labels)} labelled tickets. The live queue check
compares predictions against labelled proportions, so a shift can reflect
traffic or errors. A flag is a prediction. Actual refunds and fairness need
later outcomes. Alerts prompt investigation and never change the weights.

## Replay

The following state comes from replaying the training split in shuffled split
order using risk predictions and true queue labels. This checks the mechanics
and provides no independent performance estimate.

~~~json
{json.dumps(replay, indent=2)}
~~~

## Why ORD000266 enters the review queue

The fitted intercept is {parts["intercept"]:.6f}. Each entry below is a transformed
input times its logistic coefficient. The segment contribution sums all three
one-hot terms after standardisation and shrinkage.

{table(pd.DataFrame(terms.items(), columns=["input", "change in log odds"]), 6)}

The intercept plus the unrounded terms gives {logit:.6f} weighted log odds.
Applying the logistic function gives a **{score:.6f}** score, identical to predict_one
within 1e-12. Positive terms raise the score relative to the training centre.
The model gives refund cases double weight. The result ranks orders for review
and may overstate the real refund frequency. The 104-minute delay independently
qualifies for INR 100 under P01.
""",
    )


if __name__ == "__main__":
    main()
