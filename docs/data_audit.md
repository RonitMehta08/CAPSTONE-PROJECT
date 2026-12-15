# Order data audit

Python 3.13.5 · NumPy 2.5.5 · pandas 3.1.1

Raw shape **(4080, 21)** with **80** exact duplicates.
Keep the first copy so repeated records do not get extra weight or cross the split.
After cleaning there are 4,000 orders, 1,048 customers,
0 missing cells and 0 repeated IDs.
427 requests give a base rate of 10.675%.

## Field inventory

| field                | dtype   |   raw missing |   unique missing |
|:---------------------|:--------|--------------:|-----------------:|
| order_id             | str     |             0 |                0 |
| customer_id          | str     |             0 |                0 |
| order_date           | str     |             0 |                0 |
| order_hour           | int64   |             0 |                0 |
| city                 | str     |             0 |                0 |
| city_tier            | str     |             0 |                0 |
| cuisine_category     | str     |             0 |                0 |
| membership_level     | str     |             0 |                0 |
| payment_mode         | str     |             0 |                0 |
| weather              | str     |             0 |                0 |
| items_count          | int64   |             0 |                0 |
| order_value_inr      | int64   |             0 |                0 |
| delivery_distance_km | float64 |             0 |                0 |
| promised_eta_min     | int64   |             0 |                0 |
| actual_delivery_min  | int64   |             0 |                0 |
| restaurant_rating    | float64 |           169 |              165 |
| customer_age         | float64 |           195 |              189 |
| customer_tenure_days | int64   |             0 |                0 |
| orders_last_90d      | int64   |             0 |                0 |
| avg_order_value_inr  | int64   |             0 |                0 |
| refund_requested     | int64   |             0 |                0 |

## Raw numeric summary

| field                |     count |     mean |      std |      min |      25% |      50% |      75% |       max |
|:---------------------|----------:|---------:|---------:|---------:|---------:|---------:|---------:|----------:|
| order_hour           | 4080.0000 |  17.2833 |   3.7804 |  10.0000 |  14.0000 |  18.0000 |  20.0000 |   23.0000 |
| items_count          | 4080.0000 |   3.5892 |   1.5836 |   1.0000 |   2.0000 |   3.0000 |   5.0000 |    9.0000 |
| order_value_inr      | 4080.0000 | 397.3439 | 370.3997 |  95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.0000 |
| delivery_distance_km | 4080.0000 |   4.1320 |   2.3687 |   0.4000 |   2.4000 |   3.7000 |   5.4000 |   14.0000 |
| promised_eta_min     | 4080.0000 |  36.5123 |   9.9172 |  15.0000 |  29.0000 |  35.0000 |  42.0000 |   80.0000 |
| actual_delivery_min  | 4080.0000 |  50.9583 |  18.8397 |  13.0000 |  39.0000 |  49.0000 |  59.0000 |  290.0000 |
| restaurant_rating    | 3911.0000 |   4.0840 |   0.4919 |   2.5000 |   3.7000 |   4.1000 |   4.4000 |    5.0000 |
| customer_age         | 3885.0000 |  40.7977 |  13.8887 |  18.0000 |  28.0000 |  41.0000 |  53.0000 |   65.0000 |
| customer_tenure_days | 4080.0000 | 557.5735 | 293.4215 |   3.0000 | 417.7500 | 588.0000 | 755.0000 | 1309.0000 |
| orders_last_90d      | 4080.0000 |  10.9130 |   5.7751 |   1.0000 |   5.0000 |  13.0000 |  15.0000 |   22.0000 |
| avg_order_value_inr  | 4080.0000 | 370.7203 | 184.1743 | 156.0000 | 262.0000 | 298.5000 | 355.0000 |  963.0000 |
| refund_requested     | 4080.0000 |   0.1069 |   0.3090 |   0.0000 |   0.0000 |   0.0000 |   0.0000 |    1.0000 |

## Decisions

- Parse dates explicitly as DD-MM-YYYY to avoid swapping month and day.
- After deduplication the median restaurant rating is 4.1.
  It is a typical observed score on a bounded scale and resists extreme reviews.
  The median age of 41 years keeps the centre of the order population
  without assuming that missing ages indicate younger customers. Both fills reduce variance.
- Flag all 410 order values outside the 1.5 × IQR fences.
  Only 8 are at least INR 4,500.
  Removing the whole tail would systematically exclude ordinary high-spend customers.
- Distance in km uses [0, 3], (3, 6], (6, 10] and (10, infinity).
  Membership progresses from Basic (0) to Silver (1) to Gold (2).
  Alphabetical coding would put Gold below Silver and reverse the last upgrade.
- The risk pipeline learns scaling inside each training fold to keep validation
  and test distributions out of the transformation. A known simplification is
  that imputation, the IQR fences and customer clustering use the full population
  by design. For future validation, learn those on historical data alone.
