"""Audit the generator output before changing a single row."""

import platform

import numpy as np
import pandas as pd

from src.common import DATA, DOCS, RAW, prepare_outputs, report, table


def read_orders(path=RAW / "orders.csv"):
    return pd.read_csv(path)


def read_tickets(path=RAW / "tickets.csv"):
    return pd.read_csv(path)


def audit_orders(df):
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(include="number"),
    }


def outliers(series):
    q1, q3 = series.quantile([0.25, 0.75])
    margin = 1.5 * (q3 - q1)
    return ~series.between(q1 - margin, q3 + margin)


def clean_orders(df):
    orders = df.drop_duplicates(keep="first").copy()
    orders["order_date"] = pd.to_datetime(orders.order_date, format="%d-%m-%Y")
    for column in ["restaurant_rating", "customer_age"]:
        orders[column] = orders[column].fillna(orders[column].median())
    orders["is_high_value_order"] = outliers(orders.order_value_inr)
    if orders.isna().any().any() or not orders.order_id.is_unique:
        raise ValueError("Unexpected missing field or conflicting order IDs")
    return orders.reset_index(drop=True)


def explore(df):
    fields = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating",
    ]
    summary = df[fields].describe().T[["min", "25%", "50%", "75%", "max"]]
    summary["skew"] = df[fields].skew()
    summary["outliers"] = df[fields].apply(lambda s: outliers(s.dropna()).sum())
    corr = df.select_dtypes("number").corr()["refund_requested"]
    corr = corr.sort_values(key=abs, ascending=False)
    groups = []
    for field in ("city_tier", "payment_mode", "weather"):
        rates = df.groupby(field).refund_requested.agg(["size", "sum", "mean"])
        rates["refund %"] = rates.pop("mean") * 100
        groups.append(table(rates.reset_index()))
    return f"""# Which orders lead to a refund request?

Raw orders, including repeats, to match the audit. Each statistic excludes missing
values in the relevant fields. The modelling population is deduplicated separately.

## Distribution and outliers

{table(summary.rename_axis("field").reset_index())}

Outliers lie strictly outside Q1 − 1.5 × IQR or Q3 + 1.5 × IQR.
The largest absolute sample skew is **{summary["skew"].abs().idxmax()}**.
The long upper tail stretches far beyond its upper quartile.

## Pearson correlation with refund_requested

{table(corr.rename_axis("field").reset_index())}

The target's self-correlation is a reference only. Actual delivery time includes
both the quoted journey and any overrun. A delay feature separates the two.

## Refund requests by group

Size counts orders and sum counts requests.

{chr(10).join(g + chr(10) for g in groups)}
These are unadjusted rates. Rain and city tier also affect delay in the
generator, so group differences alone cannot isolate a payment or city effect.
"""


def main():
    prepare_outputs()
    raw = read_orders()
    audit = audit_orders(raw)
    unique = raw.drop_duplicates()
    clean = clean_orders(raw)
    clean.to_csv(DATA / "orders_clean.csv", index=False)
    fields = pd.DataFrame(
        {
            "dtype": audit["dtypes"],
            "raw missing": audit["missing"],
            "unique missing": unique.isna().sum(),
        }
    )
    report(
        DOCS / "data_audit.md",
        f"""# Order data audit

Python {platform.python_version()} · NumPy {np.__version__} · pandas {pd.__version__}

Raw shape **{audit["shape"]}** with **{audit["duplicates"]}** exact duplicates.
Keep the first copy so repeated records do not get extra weight or cross the split.
After cleaning there are {len(clean):,} orders, {clean.customer_id.nunique():,} customers,
{clean.isna().sum().sum()} missing cells and {clean.order_id.duplicated().sum()} repeated IDs.
{clean.refund_requested.sum()} requests give a base rate of {clean.refund_requested.mean():.3%}.

## Field inventory

{table(fields.rename_axis("field").reset_index())}

## Raw numeric summary

{table(audit["describe"].T.rename_axis("field").reset_index())}

## Decisions

- Parse dates explicitly as DD-MM-YYYY to avoid swapping month and day.
- After deduplication the median restaurant rating is {unique.restaurant_rating.median():g}.
  It is a typical observed score on a bounded scale and resists extreme reviews.
  The median age of {unique.customer_age.median():g} years keeps the centre of the order population
  without assuming that missing ages indicate younger customers. Both fills reduce variance.
- Flag all {clean.is_high_value_order.sum()} order values outside the 1.5 × IQR fences.
  Only {int((clean.order_value_inr >= 4500).sum())} are at least INR 4,500.
  Removing the whole tail would systematically exclude ordinary high-spend customers.
- Distance in km uses [0, 3], (3, 6], (6, 10] and (10, infinity).
  Membership progresses from Basic (0) to Silver (1) to Gold (2).
  Alphabetical coding would put Gold below Silver and reverse the last upgrade.
- The risk pipeline learns scaling inside each training fold to keep validation
  and test distributions out of the transformation. A known simplification is
  that imputation, the IQR fences and customer clustering use the full population
  by design. For future validation, learn those on historical data alone.
""",
    )
    report(DOCS / "eda_findings.md", explore(raw))


if __name__ == "__main__":
    main()
