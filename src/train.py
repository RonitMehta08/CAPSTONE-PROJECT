"""Select by training-fold ROC AUC, then evaluate the locked candidates."""

from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.common import DATA, DOCS, MODELS, SEED, report, table
from src.risk import design_matrix
from src.risk_search import NAME as SERVICE
from src.risk_search import fit_service

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = "roc_auc"


def logistic(ratio=0, *, columns=None):
    selectors = (
        []
        if columns is None
        else [ColumnTransformer([("service", "passthrough", columns)])]
    )
    return make_pipeline(
        *selectors,
        StandardScaler(),
        LogisticRegression(
            solver="liblinear",
            l1_ratio=ratio,
            alpha=5,
            random_state=SEED,
            max_iter=2000,
        ),
    )


def fit_candidates(x, y, groups):
    models = {
        "Logistic": logistic(),
        "Forest": RandomForestClassifier(
            n_estimators=120, oob_score=True, random_state=SEED
        ),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=SEED, n_jobs=2),
    }
    scores = {}
    params = {
        "Logistic": "liblinear, L2, alpha=5",
        "Forest": "120 trees, OOB",
        "XGBoost": "100 trees, default depth",
    }
    for name, model in models.items():
        scores[name] = cross_val_score(model, x, y, scoring=SCORING, cv=CV)
        model.fit(x, y)
    baseline = max(scores, key=lambda name: scores[name].mean())
    # Feature-set tuning is separate from the original, full-matrix baselines.
    # Compare the same regularisation on a smaller set of operational variables.
    compact = [
        "delay_min",
        "restaurant_rating",
        "items_count",
        "customer_tenure_days",
        *(col for col in x if col.startswith(("payment_mode_", "segment_"))),
    ]
    models["Compact logistic"] = logistic(columns=compact)
    params["Compact logistic"] = (
        f"liblinear, L2, alpha=5, {len(compact)} service inputs"
    )
    scores["Compact logistic"] = cross_val_score(
        models["Compact logistic"], x, y, scoring=SCORING, cv=CV
    )
    models["Compact logistic"].fit(x, y)
    models[SERVICE], scores[SERVICE], params[SERVICE] = fit_service(
        x, y, groups, CV, clone(models["Compact logistic"])
    )
    searches = {
        "Tuned forest": GridSearchCV(
            models["Forest"],
            {"max_depth": [4, 8, None], "min_samples_leaf": [2, 10, 25]},
            cv=CV,
            scoring=SCORING,
            n_jobs=2,
        ),
        "Tuned XGBoost": RandomizedSearchCV(
            models["XGBoost"],
            {
                "max_depth": [1, 2, 3, 5],
                "learning_rate": [0.025, 0.05, 0.1],
                "min_child_weight": [1, 5, 15],
                "subsample": [0.8, 1.0],
            },
            n_iter=10,
            random_state=SEED,
            cv=CV,
            scoring=SCORING,
            n_jobs=2,
        ),
    }
    rows = []
    for name, search in searches.items():
        search.fit(x, y)
        models[name] = search.best_estimator_
        params[name] = str(search.best_params_)
        scores[name] = np.array(
            [
                search.cv_results_[f"split{i}_test_score"][search.best_index_]
                for i in range(5)
            ]
        )
        rows.append(
            [name, len(search.cv_results_["params"]), params[name], search.best_score_]
        )
    winner = max(scores, key=lambda name: scores[name].mean())
    return (
        models,
        scores,
        params,
        baseline,
        winner,
        pd.DataFrame(rows, columns=["search", "tried", "best_params_", "CV AUC"]),
    )


def ranking_audit(y, probabilities, winner, models, scores):
    """Report ranking uncertainty and probability errors after model selection."""
    prob = probabilities[winner]
    labels = y.to_numpy()
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(labels == c) for c in (0, 1)]
    samples = []
    for _ in range(1000):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        samples.append(roc_auc_score(labels[idx], prob[idx]))
    low, high = np.quantile(samples, [0.025, 0.975])
    rows = [
        [name, average_precision_score(y, p), brier_score_loss(y, p)]
        for name, p in probabilities.items()
    ]
    folds = pd.DataFrame(scores, index=range(1, 6)).rename_axis("fold")
    service = models[SERVICE]
    names = service["features"].get_feature_names_out()
    weights = pd.Series(service[-1].coef_[0], index=names, name="coefficient")
    weights = weights.sort_values(key=abs, ascending=False)
    return f"""## What the scores mean for care

### Training-fold ROC AUC

{table(folds.reset_index())}

The previous compact model used signed delay, rating, item count, tenure, payment
indicators and segment indicators. The new search allows late-only minutes,
a large-basket indicator and different penalties on segment effects.
The service model's mean advantage over compact logistic is
{scores[SERVICE].mean() - scores["Compact logistic"].mean():.4f}.
It leads on {sum(scores[SERVICE] > scores["Compact logistic"])} of five folds.
The separate customer-disjoint check in risk_validation.md repeats the full
logistic search inside each outer fold to assess sensitivity to selection.

### Test ranking and probability quality

{table(pd.DataFrame(rows, columns=["candidate", "average precision", "Brier score"]))}

Average precision summarises the precision–recall curve. The no-skill reference
is the positive fraction ({y.mean():.4f}). Brier score is the mean squared probability
error, where lower is better. Neither measure changed model selection.

The selected model's test ROC AUC has an approximate 95% percentile interval
of **{low:.4f} to {high:.4f}** from 1,000 stratified bootstrap samples (seed 42).
Each resample keeps {len(groups[1])} positives and {len(groups[0])} negatives.
This treats orders as independent and holds the model fixed. Repeated customers,
model selection and future drift introduce uncertainty outside this interval.

### Service logistic coefficients

{table(weights.rename_axis("standardised input").reset_index())}

Coefficients describe changes in weighted log odds per transformed unit.
After standardisation each segment column is multiplied by {service["features"].transformer_weights["segment"]}.
Changing segments switches two indicators. The positive class has weight
{service[-1].class_weight[1]}, so its probability output is a weighted score for
triage and can overstate the actual chance of a refund. A higher recall can
come with more false alarms and higher Brier error.
"""


def counts(y, prob, threshold):
    flag = prob >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(
        y, flag, average="binary", zero_division=0
    )
    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "precision": p,
        "recall": r,
        "F1": f,
    }


def fairness(x, y, prob, threshold):
    rows = []
    for tier in ("Metro", "Tier-2"):
        mask = x["city_tier_" + tier].eq(1)
        m = counts(y[mask], prob[mask], threshold)
        rows.append(
            {
                "tier": tier,
                "orders": mask.sum(),
                "positives": y[mask].sum(),
                "flagged": (prob[mask] >= threshold).mean(),
                "recall": m["recall"],
                "precision": m["precision"],
                "FPR": m["FP"] / (m["FP"] + m["TN"]),
            }
        )
    result = pd.DataFrame(rows)
    gaps = result.iloc[:, 3:].diff().iloc[1].abs()
    verdict = pd.DataFrame(
        {"absolute gap": gaps, "within 5 pp": np.where(gaps <= 0.05, "yes", "no")}
    )
    return table(result) + "\n\n" + table(verdict.rename_axis("metric").reset_index())


def interpret(forest, x, y, test, truth):
    weights = {}
    for label, ratio in [("L2", 0), ("L1", 1)]:
        coef = logistic(ratio).fit(x, y)[-1].coef_[0]
        weights[label] = x.columns[coef == 0].tolist()
    impurity = pd.Series(forest.feature_importances_, index=x.columns).nlargest(10)
    perm = permutation_importance(
        forest, test, truth, scoring=SCORING, n_repeats=10, random_state=SEED
    )
    ranking = pd.DataFrame(
        {"AUC drop": perm.importances_mean, "SD": perm.importances_std}, index=x.columns
    )
    ranking = ranking.loc[impurity.index]
    weak = ranking.index[ranking["AUC drop"] <= ranking.SD].tolist()
    return f"""## Regularisation and interpretation

At alpha 5 with liblinear on standardised inputs, L2 has {len(weights["L2"])} exact zeros
and L1 has {len(weights["L1"])}. L1 removes {", ".join(weights["L1"]) or "no features"}.
With correlated or complementary dummies an exact zero can mean another column
carries equivalent information.

Baseline forest OOB accuracy is {forest.oob_score_:.4f}.

{table(impurity.rename("impurity").rename_axis("feature").reset_index())}

Delay measures a broken promise and low restaurant ratings can indicate service failures.
Delay, delay ratio and actual duration share information, so importance can split across them.

### Same ten features after permutation

{table(ranking.rename_axis("feature").reset_index(), 5)}

Mean loss of test ROC AUC across ten permutations per column, for reporting only.
No clear incremental signal by a one-SD heuristic (drop ≤ SD) for {", ".join(weak) or "none"}.
This is descriptive. Correlated inputs can mask useful predictors and impurity
can reward continuous noise because it offers many possible split points.
"""


def main():
    orders = pd.read_csv(DATA / "orders_model.csv")
    x, test, y, truth = train_test_split(
        design_matrix(orders),
        orders.refund_requested,
        stratify=orders.refund_requested,
        test_size=0.2,
        random_state=SEED,
    )
    models, scores, params, baseline, winner, tuning = fit_candidates(
        x, y, orders.loc[x.index, "customer_id"]
    )
    print("Locked CV winner", winner, scores[winner].mean(), params[winner], flush=True)
    metrics, probabilities = {}, {}
    for name, model in models.items():
        prob = probabilities[name] = model.predict_proba(test)[:, 1]
        train_auc = roc_auc_score(y, model.predict_proba(x)[:, 1])
        gap = train_auc - scores[name].mean()
        metrics[name] = {
            **counts(truth, prob, 0.5),
            "test AUC": roc_auc_score(truth, prob),
            "train AUC": train_auc,
            "CV mean": scores[name].mean(),
            "CV SD": scores[name].std(),
            "gap": gap,
            "overfit?": "likely" if gap > 0.05 else "limited evidence",
        }
    registry = []
    for version, name in [("v1", baseline), ("v2", winner)]:
        filename = f"model_{version}.pkl"
        joblib.dump(models[name], MODELS / filename, compress=3)
        registry.append(
            [
                filename,
                "data/processed/orders_model.csv",
                name,
                params[name],
                metrics[name]["test AUC"],
                metrics[name]["F1"],
                date.today().isoformat(),
            ]
        )
    report(
        MODELS / "model_registry.md",
        "# Refund model registry\n\n"
        + table(
            pd.DataFrame(
                registry,
                columns=[
                    "file",
                    "training source",
                    "model",
                    "settings",
                    "AUC",
                    "F1 at 0.5",
                    "date",
                ],
            )
        )
        + "\n\nBoth versions use the same 80% training partition. v1 compares the three original full-feature baselines. v2 also considers compact logistic, the service logistic search and both tree searches.",
    )
    prob = probabilities[winner]
    costs = pd.DataFrame(
        [dict(threshold=t, **counts(truth, prob, t)) for t in (0.2, 0.3, 0.4, 0.5)]
    )
    costs["INR"] = 15 * costs.FP + 120 * costs.FN
    threshold = costs.loc[costs.INR.idxmin(), "threshold"]
    comparison = pd.DataFrame(
        [
            {"candidate": name, **counts(truth, probabilities[name], threshold)}
            for name in ("Tuned XGBoost", "Compact logistic", SERVICE)
        ]
    )
    comparison["INR"] = 15 * comparison.FP + 120 * comparison.FN
    split = pd.DataFrame(
        [
            {
                "split": name,
                "negative": int((s == 0).sum()),
                "positive": int(s.sum()),
                "rate": s.mean(),
            }
            for name, s in [("train", y), ("test", truth)]
        ]
    )
    results = pd.DataFrame(metrics).T.rename_axis("model").reset_index()
    cm = confusion_matrix(truth, probabilities["Logistic"] >= 0.5)
    report(
        DOCS / "modelling_report.md",
        f"""# Refund risk after delivery

{(DOCS / "segments.md").read_text(encoding="utf-8").strip()}

## Stratified order split

{table(split, 6)}

Always predicting no refund reaches **{1 - truth.mean():.3%}** accuracy.
It misses every request. The majority class can therefore conceal a useless queue.

## Test results at 0.50 and training stability

{table(results[["model", "precision", "recall", "F1", "test AUC", "train AUC", "CV mean", "CV SD", "gap", "overfit?"]])}

Train AUC minus five-fold stratified training CV AUC gives the gap.
A gap above 0.05 is a warning heuristic. Search scores reuse the tuning folds
and can be optimistic. The order split allows returning customers on both sides.
IDs, city name, original membership string, raw date and target are excluded.
Segment and distance band use one-hot indicators. Scaling for logistic regression
is fitted separately inside each fold.

### Logistic confusion matrix

{table(pd.DataFrame(cm, columns=["predicted 0", "predicted 1"]).rename_axis("actual").reset_index())}

### Confusion counts for all candidates

{table(results[["model", "TN", "FP", "FN", "TP"]])}

## Tuning on the training partition

{table(tuning)}

ROC AUC compares ranking across thresholds even when negatives dominate.
The forest grid tests every pair of depth and minimum leaf size.
RandomizedSearchCV samples ten of 72 boosting configurations with seed 42.
Both searches refit their best estimator on all training rows.
The highest mean CV AUC selects **{baseline}** for v1 among the original three
baselines and **{winner}** across all seven candidates for v2. The service
logistic search used {params[SERVICE]}. See risk_validation.md for all
training-only combinations. The first six models had already been published.
Only the training folds determined the revised winner.
An independent future cohort would give a stronger estimate of generalisation.

{ranking_audit(truth, probabilities, winner, models, scores)}

## Operating cost

{table(costs)}

Each false alarm costs INR 15 and each missed request INR 120.
**RISK_THRESHOLD = {threshold:g}** minimises cost among these four cutoffs.
Selecting it on this test set makes the reported operating cost optimistic
and a fresh time window is needed to estimate future savings.

### Review of the change at the same cutoff

{table(comparison)}

The previous v2 used compact logistic regression at 0.20. This table applies
the new cutoff to all three models for reporting only. Ranking by training-fold
ROC AUC does not guarantee lower cost at a particular operating point.

{interpret(models["Forest"], x, y, test, truth)}

## City tier audit at {threshold:g}

{fairness(test, truth, prob, threshold)}

Flagged share measures demographic parity. Equalized odds compares recall and
false positive rate (FPR). Precision separately describes how often a flag is right.
Treat gaps up to five percentage points as provisionally acceptable for outreach.
Larger gaps warrant investigation. Tier-2 has few positives, so these estimates
are indicative only. Collect more Tier-2 outcomes and test reweighting by tier
and outcome in training, then verify gaps and costs on a later validation slice.
No score authorises rejection.
""",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
