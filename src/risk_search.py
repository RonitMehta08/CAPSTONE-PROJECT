"""Training-only feature, penalty and class-weight search for refund triage."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.common import DOCS, SEED, report, table

NAME = "Service logistic"
WEIGHTS = [1.0, 1.5, 2.0]


def service_inputs(x):
    """Derive row-local predictors. Preserve signed delay in the shared order table."""
    return x.assign(
        late_minutes=x.delay_min.clip(lower=0),
        large_basket=x.items_count.ge(5).astype(float),
        tenure_first_year=x.customer_tenure_days.clip(upper=365),
    )


def make_search(x, cv):
    segments = [c for c in x if c.startswith("segment_")]
    payments = [c for c in x if c.startswith("payment_mode_")]
    core = ["late_minutes", "restaurant_rating", "large_basket"]
    wallet = ["payment_mode_Wallet"]
    designs = {
        "Compact": [
            "delay_min",
            "restaurant_rating",
            "items_count",
            "customer_tenure_days",
            *payments,
        ],
        "All payments": [*core, "tenure_first_year", *payments],
        "Wallet and tenure": [*core, "tenure_first_year", *wallet],
        "Wallet": core + wallet,
        "Service": core,
    }
    grid = []
    for label, columns in designs.items():
        # Vary one regularisation control at a time for the two smaller designs.
        settings = [(5, 1.0)]
        if label in ("Service", "Wallet"):
            settings += [(a, 1.0) for a in (1, 25, 125)]
            settings += [(5, s) for s in (0.25, 0.1, 0.05)]
        for alpha, scale in settings:
            transform = ColumnTransformer(
                [
                    ("order", StandardScaler(), columns),
                    ("segment", StandardScaler(), segments),
                ],
                transformer_weights={"segment": scale},
                verbose_feature_names_out=False,
            )
            grid.append(
                {
                    "features": [transform],
                    "classifier__alpha": [alpha],
                    "classifier__class_weight": [{0: 1, 1: w} for w in WEIGHTS],
                }
            )
    pipe = Pipeline(
        [
            ("derive", FunctionTransformer(service_inputs)),
            ("features", "passthrough"),
            (
                "classifier",
                LogisticRegression(solver="lbfgs", max_iter=2000, random_state=SEED),
            ),
        ]
    )
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, error_score="raise")
    return search, designs


def selection(search, designs):
    params = search.best_params_
    features = params["features"]
    columns = features.transformers[0][2]
    design = next(name for name, fields in designs.items() if fields == columns)
    scale = features.transformer_weights["segment"]
    weight = params["classifier__class_weight"][1]
    return design, params["classifier__alpha"], scale, weight


def fold_scores(search):
    return np.array(
        [
            search.cv_results_[f"split{i}_test_score"][search.best_index_]
            for i in range(search.n_splits_)
        ]
    )


def diagnose(x, y, groups, old_model):
    """Exclude every validation customer from each outer fit, including its inner search."""
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, val) in enumerate(outer.split(x, y, groups), 1):
        assert set(groups.iloc[tr]).isdisjoint(groups.iloc[val])
        train, valid = x.iloc[tr], x.iloc[val]
        search, designs = make_search(train, inner)
        search.fit(train, y.iloc[tr])
        design, alpha, scale, weight = selection(search, designs)
        for label, model in [
            ("Compact", old_model.fit(train, y.iloc[tr])),
            ("Nested search", search.best_estimator_),
        ]:
            scores = model.predict_proba(valid)[:, 1]
            actual = y.iloc[val].to_numpy()
            flags = scores >= 0.2
            tp = int(actual[flags].sum())
            fp = int(flags.sum()) - tp
            fn = int(actual.sum()) - tp
            rows.append(
                {
                    "fold": fold,
                    "method": label,
                    "orders": len(val),
                    "positives": int(actual.sum()),
                    "AUC": roc_auc_score(actual, scores),
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "Brier": brier_score_loss(actual, scores),
                    "inner choice (design / alpha / scale / weight)": (
                        f"{design} / {alpha} / {scale} / {weight}"
                        if label == "Nested search"
                        else "fixed"
                    ),
                }
            )
    results = pd.DataFrame(rows)
    summary = []
    for label, block in results.groupby("method"):
        tp, fp, fn = block.TP.sum(), block.FP.sum(), block.FN.sum()
        summary.append(
            {
                "method": label,
                "mean AUC": block.AUC.mean(),
                "AUC SD": block.AUC.std(ddof=0),
                "recall": tp / (tp + fn),
                "precision": tp / (tp + fp),
                "checks": tp + fp,
                "cost INR": 15 * fp + 120 * fn,
                "Brier": np.average(block.Brier, weights=block.orders),
            }
        )
    return results, pd.DataFrame(summary)


def fit_service(x, y, groups, cv, old_model):
    """All inputs are rows of the outer 80% training partition."""
    search, designs = make_search(x, cv)
    search.fit(x, y)
    design, alpha, scale, weight = selection(search, designs)
    settings = f"{design}, lbfgs, L2 alpha={alpha}, segment scale={scale}, positive weight={weight}"
    print(settings, search.best_score_, flush=True)
    folds, summary = diagnose(x, y, groups, old_model)
    results = search.cv_results_
    variants = []
    for i, p in enumerate(results["params"]):
        cols = p["features"].transformers[0][2]
        label = next(name for name, fields in designs.items() if fields == cols)
        variants.append(
            [
                label,
                p["classifier__alpha"],
                p["features"].transformer_weights["segment"],
                p["classifier__class_weight"][1],
                results["mean_test_score"][i],
                results["std_test_score"][i],
            ]
        )
    tuning = pd.DataFrame(
        variants,
        columns=["design", "alpha", "segment scale", "positive weight", "CV AUC", "SD"],
    )
    report(
        DOCS / "risk_validation.md",
        f"""# Training-only checks for refund risk

The original 80% partition contains {len(x):,} orders and {int(y.sum())} refund requests.
No holdout outcomes enter this search. The existing 800-order results had been
published before this experiment, so the holdout is a repeat benchmark.

## Feature and weight search

{len(tuning)} combinations use the same five stratified folds, seed 42, and mean ROC AUC.
The best training result is **{search.best_score_:.6f}** with {settings}.

All configurations include the three segment indicators. The original compact inputs
provide a reference. The other designs use minutes past the promise (zero when early),
restaurant rating and a five-or-more-item indicator. These transformations are informed
by the supplied synthetic generator. Every coefficient is learned from training data.
No simulated logits, random draws, IDs or target-derived predictors enter the fit.

| Design | Additional inputs beyond those three and segment |
|---|---|
| Service | None |
| Wallet | Wallet indicator |
| Wallet and tenure | Wallet indicator and tenure capped at one year |
| All payments | All payment indicators and first-year tenure |
| Compact | Uses signed delay, item count, rating, uncapped tenure and all payment indicators instead |

Each fold fits its own scalers. Shrinking the standardised segment columns increases
their effective L2 penalty. Positive examples get 1, 1.5 or 2 times the weight of
negatives. This can increase recall, workload and probability error. The output of a
weighted logistic fit is a **weighted risk score**, not a calibrated refund frequency.
An exploratory training-only check without segment was excluded from the candidate
set because the project requires segment encoding.

## Customer-disjoint stress test

For each outer fold, keep entire customer histories together and rerun the complete
inner five-fold search on the remaining customers. Compare with the previous compact
model refitted on identical rows. This is a diagnostic of the new search, separate
from the assignment's stratified split. No outer result selects settings.
Full-population imputation and unsupervised clustering remain the brief's simplifications.

{table(summary, 5)}

AUC is the mean over outer folds. Recall, precision and cost pool predictions at
0.20, the existing operating point, without optimising it here. A lower Brier
score means smaller probability errors. Checks count all flagged orders.

{table(folds, 5)}

## Complete inner search on the training partition

{table(tuning.sort_values("CV AUC", ascending=False), 6)}

Very similar scores can change order on fresh data. The candidate families were
explored on training folds before this diagnostic, so another independent cohort
is still needed to measure generalisation.
""",
    )
    return search.best_estimator_, fold_scores(search), settings
