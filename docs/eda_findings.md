# Which orders lead to a refund request?

Raw orders, including repeats, to match the audit. Each statistic excludes missing
values in the relevant fields. The modelling population is deduplicated separately.

## Distribution and outliers

| field                |     min |      25% |      50% |      75% |       max |    skew |   outliers |
|----------------------|---------|----------|----------|----------|-----------|---------|------------|
| order_value_inr      | 95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.0000 | 12.3420 |        421 |
| delivery_distance_km |  0.4000 |   2.4000 |   3.7000 |   5.4000 |   14.0000 |  1.0593 |        106 |
| actual_delivery_min  | 13.0000 |  39.0000 |  49.0000 |  59.0000 |  290.0000 |  2.6294 |        108 |
| restaurant_rating    |  2.5000 |   3.7000 |   4.1000 |   4.4000 |    5.0000 | -0.1385 |         13 |

Outliers lie strictly outside Q1 − 1.5 × IQR or Q3 + 1.5 × IQR.
The largest absolute sample skew is **order_value_inr**.
The long upper tail stretches far beyond its upper quartile.

## Pearson correlation with refund_requested

| field                |   refund_requested |
|----------------------|--------------------|
| refund_requested     |             1.0000 |
| actual_delivery_min  |             0.3343 |
| restaurant_rating    |            -0.1204 |
| order_hour           |             0.0769 |
| items_count          |             0.0512 |
| orders_last_90d      |            -0.0337 |
| avg_order_value_inr  |             0.0334 |
| delivery_distance_km |             0.0197 |
| promised_eta_min     |             0.0170 |
| customer_tenure_days |            -0.0154 |
| customer_age         |            -0.0062 |
| order_value_inr      |             0.0004 |

The target's self-correlation is a reference only. Actual delivery time includes
both the quoted journey and any overrun. A delay feature separates the two.

## Refund requests by group

Size counts orders and sum counts requests.

| city_tier   |   size |   sum |   refund % |
|-------------|--------|-------|------------|
| Metro       |   3242 |   326 |    10.0555 |
| Tier-2      |    838 |   110 |    13.1265 |

| payment_mode     |   size |   sum |   refund % |
|------------------|--------|-------|------------|
| Card             |    758 |    83 |    10.9499 |
| Cash on Delivery |    696 |    84 |    12.0690 |
| UPI              |   2208 |   221 |    10.0091 |
| Wallet           |    418 |    48 |    11.4833 |

| weather   |   size |   sum |   refund % |
|-----------|--------|-------|------------|
| Clear     |   3299 |   323 |     9.7908 |
| Rain      |    781 |   113 |    14.4686 |

These are unadjusted rates. Rain and city tier also affect delay in the
generator, so group differences alone cannot isolate a payment or city effect.
