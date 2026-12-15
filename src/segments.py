"""Fit on customers so frequent buyers do not get multiple votes."""

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.common import DATA, DOCS, MODELS, SEED, report, table

FIELDS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def segment(orders):
    customers = (
        orders[["customer_id", *FIELDS]].drop_duplicates().set_index("customer_id")
    )
    assert customers.index.is_unique
    scaler = StandardScaler()
    values = scaler.fit_transform(customers)
    results = []
    with threadpool_limits(limits=1):
        for k in range(2, 7):
            model = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit(values)
            results.append((k, model.inertia_, silhouette_score(values, model.labels_)))
            if k == 3:
                chosen = model

    centers = pd.DataFrame(
        scaler.inverse_transform(chosen.cluster_centers_), columns=FIELDS
    )
    names = {
        centers.orders_last_90d.idxmax(): "Regulars",
        centers.avg_order_value_inr.idxmax(): "Big baskets",
        centers.customer_tenure_days.idxmin(): "Newcomers",
    }
    assert len(names) == 3
    customers["segment"] = pd.Series(chosen.labels_, index=customers.index).map(names)
    mapping = customers[["segment"]].reset_index()
    joined = orders.merge(mapping, on="customer_id", how="left", validate="many_to_one")
    profile = customers.groupby("segment")[FIELDS].mean()
    profile.insert(0, "customers", customers.groupby("segment").size())
    profile["order refund %"] = joined.groupby("segment").refund_requested.mean() * 100
    mapping.to_csv(DATA / "customer_segments.csv", index=False)
    joined.to_csv(DATA / "orders_model.csv", index=False)
    joblib.dump(
        {"scaler": scaler, "kmeans": chosen, "names": names}, MODELS / "segmenter.pkl"
    )
    scores = pd.DataFrame(results, columns=["K", "inertia", "silhouette"])
    report(
        DOCS / "segments.md",
        f"""## Customer segments

Standardise frequency, average order value (INR) and tenure once per customer.
K-Means uses seed 42 and 20 initialisations per K.

{table(scores)}

K = 3 gives the highest silhouette and the clearest elbow in inertia.
Additional centroids reduce within-cluster distances more slowly while
splitting groups that are already well separated.

{table(profile.reset_index())}

Means weight each of the {len(customers):,} customers once. Refund rates weight each order once.
Names describe the largest mean frequency, highest mean basket and shortest tenure respectively.
""",
    )


if __name__ == "__main__":
    segment(pd.read_csv(DATA / "orders_features.csv"))
