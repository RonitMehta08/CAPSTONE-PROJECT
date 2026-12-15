"""Replay selection on training rows and evaluate one fixed mitigation there."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from threadpoolctl import threadpool_limits

from src.common import DATA, DOCS, SEED, report, table
from src.predict import RISK_THRESHOLD, load_model
from src.risk import design_matrix
from src.risk_search import make_search, selection
from src.tools import check_delay_compensation


def independence_weights(tier, outcome):
    """Give each tier/outcome cell its expected mass under independence."""
    cells = pd.DataFrame({"tier": tier, "label": outcome})
    n_tier = cells.groupby("tier").label.transform("size")
    n_label = cells.groupby("label").tier.transform("size")
    joint = cells.groupby(["tier", "label"]).tier.transform("size")
    weights = n_tier * n_label / (len(cells) * joint)
    if not np.isclose(weights.sum(), len(cells)):
        raise ValueError("Each tier needs both classes in the fitting fold")
    return weights.to_numpy()


def grouped_predictions(orders, x, model):
    """Cross-fit a frozen configuration with and without additional cell weights."""
    y = orders.refund_requested
    groups = orders.customer_id
    tier = orders.city_tier_Metro
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = pd.DataFrame(
        index=orders.index, columns=["Current", "Reweighted"], dtype=float
    )
    covered = np.zeros(len(orders), dtype=int)
    for fit, valid in split.split(x, y, groups):
        assert not set(groups.iloc[fit]).intersection(groups.iloc[valid])
        weights = independence_weights(tier.iloc[fit], y.iloc[fit])
        for name, w in [("Current", None), ("Reweighted", weights)]:
            candidate = clone(model)
            candidate.fit(x.iloc[fit], y.iloc[fit], classifier__sample_weight=w)
            scores.loc[orders.index[valid], name] = candidate.predict_proba(
                x.iloc[valid]
            )[:, 1]
        covered[valid] += 1
    assert (covered == 1).all() and scores.notna().all().all()
    return scores


def summarize(orders, scores):
    rows, gaps = [], []
    metrics = ["flagged", "recall", "precision", "FPR"]
    for method in scores:
        for tier in ("Metro", "Tier-2"):
            mask = orders["city_tier_" + tier].eq(1)
            actual = orders.loc[mask, "refund_requested"].eq(1)
            predicted = scores.loc[mask, method] >= RISK_THRESHOLD
            tp = int((predicted & actual).sum())
            fp = int((predicted & ~actual).sum())
            fn = int((~predicted & actual).sum())
            rows.append(
                {
                    "method": method,
                    "tier": tier,
                    "orders": len(actual),
                    "positives": int(actual.sum()),
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "flagged": predicted.mean(),
                    "recall": tp / (tp + fn),
                    "precision": tp / (tp + fp) if tp + fp else 0,
                    "FPR": fp / int((~actual).sum()),
                    "INR": 15 * fp + 120 * fn,
                }
            )
        left, right = rows[-2:]
        gaps.append(
            {
                "method": method,
                **{key: 100 * abs(left[key] - right[key]) for key in metrics},
                "total INR": left["INR"] + right["INR"],
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def credit_audit(orders):
    """Compare the order tool to independent inclusive P01 bands by tier."""
    delay = orders.actual_delivery_min - orders.promised_eta_min
    expected = np.select([delay >= 60, delay >= 30], [100, 50], default=0)
    delivered = orders.order_id.map(
        lambda oid: check_delay_compensation(oid)["amount_inr"]
    )
    checks = pd.DataFrame(
        {
            "tier": np.where(orders.city_tier_Metro == 1, "Metro", "Tier-2"),
            "orders": 1,
            "INR 0": expected == 0,
            "INR 50": expected == 50,
            "INR 100": expected == 100,
            "errors": delivered.to_numpy() != expected,
        }
    )
    return checks.groupby("tier", as_index=False).sum()


def main():
    orders = pd.read_csv(DATA / "orders_model.csv")
    train, _ = train_test_split(
        orders, stratify=orders.refund_requested, test_size=0.2, random_state=SEED
    )
    x = design_matrix(train)
    model = load_model("v2")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search, designs = make_search(x, cv)
    search.fit(x, train.refund_requested)
    design, alpha, scale, positive_weight = selection(search, designs)
    replay = search.predict_proba(x)[:, 1]
    delta = abs(replay - model.predict_proba(x)[:, 1]).max()
    assert delta < 1e-9
    scores = grouped_predictions(train, x, model)
    results, gaps = summarize(train, scores)
    credits = credit_audit(train)
    assert credits.errors.sum() == 0
    changes = gaps.set_index("method").diff().iloc[-1]
    report(
        DOCS / "fairness_audit.md",
        f"""# City-tier mitigation check

## Can the training partition reproduce the stored model?

The fixed stratified split yields {len(train):,} training orders from
{train.customer_id.nunique():,} customers. After splitting, this script uses only those
training rows. Repeating the {len(search.cv_results_["params"])}-configuration logistic
search with seed 42 gives mean CV AUC **{search.best_score_:.6f}**.
The winning design is {design}, with L2 alpha {alpha}, segment scale {scale}
and positive weight {positive_weight}. The largest absolute difference in training
scores against the stored v2 pipeline is {delta:.3g}.

This verifies reproducibility. Earlier holdout results had already been seen.
Replaying selection cannot turn that same holdout into a fresh sample.

## Test one change without altering the deployed rule

Keep the selected feature set, regularisation, positive class weight and
cutoff {RISK_THRESHOLD:.2f} fixed. In five outer folds, keep all orders of a customer
together. Each order contributes one prediction from a model fitted on other
customers. Both versions fit their scalers only on the fitting side.

In each fitting fold, multiply the existing class weights by the expected size
of the tier/outcome cell under independence divided by its observed size.
For a cell with n orders, the extra weight is **tier count × outcome count /
(fold size × n)**. No tier-specific decision cutoff is used.
The saved model and the official 800-order evaluation remain unchanged.

{table(results)}

### Absolute gaps in percentage points

{table(gaps)}

Reweighting changes the recall gap by {changes["recall"]:+.2f} percentage points,
the false positive rate gap by {changes["FPR"]:+.2f} points and total cost by
INR {int(changes["total INR"]):+,}. Negative changes mean smaller gaps or lower cost.
The cost uses INR 15 per false alarm and INR 120 per miss.

These are diagnostics of a fixed configuration chosen on the training partition.
The separate nested search in risk_validation.md refits the search inside each
outer fold. Full-population cleaning and segmentation are shared simplifications.
Differences in delay exposure can persist even when the training prevalence is
equalised. Keep human review and collect mature outcomes in a later period
before deciding whether a mitigation is appropriate.

## Separate check of compensation by tier

For each training order, compare the P01 tool output to the expected amount
derived from the actual and promised times. A delay of 30–59 minutes earns
INR 50 and a delay of 60 minutes or more earns INR 100.

{table(credits)}

The tool uses no score or tier input to set the amount. Correct credits
do not resolve disparities in which orders are flagged for outreach.
""",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
