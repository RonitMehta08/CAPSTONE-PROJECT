## Customer segments

Standardise frequency, average order value (INR) and tenure once per customer.
K-Means uses seed 42 and 20 initialisations per K.

|   K |   inertia |   silhouette |
|-----|-----------|--------------|
|   2 | 1473.6338 |       0.5337 |
|   3 |  465.9061 |       0.7000 |
|   4 |  362.4480 |       0.5825 |
|   5 |  305.2187 |       0.5777 |
|   6 |  260.3546 |       0.4917 |

K = 3 gives the highest silhouette and the clearest elbow in inertia.
Additional centroids reduce within-cluster distances more slowly while
splitting groups that are already well separated.

| segment     |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   order refund % |
|-------------|-------------|-------------------|-----------------------|------------------------|------------------|
| Big baskets |         270 |            5.1222 |              740.0037 |               510.9926 |          12.7778 |
| Newcomers   |         366 |            2.2213 |              325.9481 |                60.9863 |          11.4074 |
| Regulars    |         412 |           14.0049 |              278.5850 |               704.5728 |           9.9040 |

Means weight each of the 1,048 customers once. Refund rates weight each order once.
Names describe the largest mean frequency, highest mean basket and shortest tenure respectively.
