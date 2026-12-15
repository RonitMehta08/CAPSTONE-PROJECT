# Refund risk after delivery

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

## Stratified order split

| split   |   negative |   positive |     rate |
|---------|------------|------------|----------|
| train   |       2858 |        342 | 0.106875 |
| test    |        715 |         85 | 0.106250 |

Always predicting no refund reaches **89.375%** accuracy.
It misses every request. The majority class can therefore conceal a useless queue.

## Test results at 0.50 and training stability

| model            |   precision |   recall |     F1 |   test AUC |   train AUC |   CV mean |   CV SD |    gap | overfit?         |
|------------------|-------------|----------|--------|------------|-------------|-----------|---------|--------|------------------|
| Logistic         |      0.9000 |   0.2118 | 0.3429 |     0.7926 |      0.7895 |    0.7646 |  0.0255 | 0.0249 | limited evidence |
| Forest           |      0.9444 |   0.2000 | 0.3301 |     0.7353 |      1.0000 |    0.7346 |  0.0151 | 0.2654 | likely           |
| XGBoost          |      0.6522 |   0.1765 | 0.2778 |     0.7215 |      1.0000 |    0.7164 |  0.0162 | 0.2836 | likely           |
| Compact logistic |      0.9000 |   0.2118 | 0.3429 |     0.7930 |      0.7832 |    0.7772 |  0.0270 | 0.0060 | limited evidence |
| Tuned forest     |      1.0000 |   0.1765 | 0.3000 |     0.7797 |      0.8138 |    0.7645 |  0.0316 | 0.0493 | limited evidence |
| Tuned XGBoost    |      0.9474 |   0.2118 | 0.3462 |     0.7974 |      0.8045 |    0.7739 |  0.0297 | 0.0306 | limited evidence |

Train AUC minus five-fold stratified training CV AUC gives the gap.
A gap above 0.05 is a warning heuristic. Search scores reuse the tuning folds
and can be optimistic. The order split allows returning customers on both sides.
IDs, city name, original membership string, raw date and target are excluded.
Segment and distance band use one-hot indicators. Scaling for logistic regression
is fitted separately inside each fold.

### Logistic confusion matrix

|   actual |   predicted 0 |   predicted 1 |
|----------|---------------|---------------|
|        0 |           713 |             2 |
|        1 |            67 |            18 |

### Confusion counts for all candidates

| model            |   TN |   FP |   FN |   TP |
|------------------|------|------|------|------|
| Logistic         |  713 |    2 |   67 |   18 |
| Forest           |  714 |    1 |   68 |   17 |
| XGBoost          |  707 |    8 |   70 |   15 |
| Compact logistic |  713 |    2 |   67 |   18 |
| Tuned forest     |  715 |    0 |   70 |   15 |
| Tuned XGBoost    |  714 |    1 |   67 |   18 |

## Tuning on the training partition

| search        |   tried | best_params_                                                                    |   CV AUC |
|---------------|---------|---------------------------------------------------------------------------------|----------|
| Tuned forest  |       9 | {'max_depth': 4, 'min_samples_leaf': 25}                                        |   0.7645 |
| Tuned XGBoost |      10 | {'subsample': 0.8, 'min_child_weight': 5, 'max_depth': 1, 'learning_rate': 0.1} |   0.7739 |

ROC AUC compares ranking across thresholds even when negatives dominate.
The forest grid tests every pair of depth and minimum leaf size.
RandomizedSearchCV samples ten of 72 boosting configurations with seed 42.
Both searches refit their best estimator on all training rows.
The highest mean CV AUC selects **Logistic** for v1 among the original three
baselines and **Compact logistic** across all six candidates for v2. The compact candidate
was added during a later review. Results for the original models had already
been published. Only the training folds determined the revised winner.
An independent future cohort would give a stronger estimate of generalisation.

## What the scores mean for care

### Training-fold ROC AUC

|   fold |   Logistic |   Forest |   XGBoost |   Compact logistic |   Tuned forest |   Tuned XGBoost |
|--------|------------|----------|-----------|--------------------|----------------|-----------------|
|      1 |     0.7836 |   0.7634 |    0.7392 |             0.8059 |         0.7855 |          0.8022 |
|      2 |     0.7700 |   0.7314 |    0.7068 |             0.7770 |         0.7901 |          0.7829 |
|      3 |     0.7147 |   0.7225 |    0.7044 |             0.7264 |         0.7098 |          0.7179 |
|      4 |     0.7821 |   0.7336 |    0.6990 |             0.7865 |         0.7893 |          0.7935 |
|      5 |     0.7725 |   0.7222 |    0.7325 |             0.7901 |         0.7477 |          0.7731 |

The compact model tests one feature-set change at the same L2 strength.
It uses delay, rating, item count, tenure, payment indicators and segment indicators.
This reduces redundant duration inputs and omits age, geography and calendar fields.
Its mean advantage over tuned XGBoost is 0.0033.
The compact model leads on 3 of five folds. Treat a small lead cautiously.

### Test ranking and probability quality

| candidate        |   average precision |   Brier score |
|------------------|---------------------|---------------|
| Logistic         |              0.4670 |        0.0739 |
| Forest           |              0.4536 |        0.0768 |
| XGBoost          |              0.3924 |        0.0834 |
| Compact logistic |              0.4812 |        0.0731 |
| Tuned forest     |              0.4464 |        0.0782 |
| Tuned XGBoost    |              0.4750 |        0.0735 |

Average precision summarises the precision–recall curve. The no-skill reference
is the positive fraction (0.1062). Brier score is the mean squared probability
error, where lower is better. Neither measure changed model selection.

The selected model's test ROC AUC has an approximate 95% percentile interval
of **0.7421 to 0.8424** from 1,000 stratified bootstrap samples (seed 42).
Each resample keeps 85 positives and 715 negatives.
This treats orders as independent and holds the model fixed. Repeated customers,
model selection and future drift introduce uncertainty outside this interval.

### Compact logistic coefficients

| standardised input            |   coefficient |
|-------------------------------|---------------|
| delay_min                     |        1.0319 |
| restaurant_rating             |       -0.4339 |
| items_count                   |        0.1526 |
| payment_mode_UPI              |       -0.0989 |
| customer_tenure_days          |       -0.0685 |
| segment_Big baskets           |        0.0546 |
| payment_mode_Cash on Delivery |        0.0507 |
| payment_mode_Card             |        0.0467 |
| payment_mode_Wallet           |        0.0399 |
| segment_Regulars              |       -0.0270 |
| segment_Newcomers             |       -0.0218 |

Coefficients describe changes in predicted log odds per training standard deviation,
conditional on the other inputs. Payment and segment indicators form groups, so
changing categories switches two indicators. These associations do not imply causation.


## Operating cost

|   threshold |   TN |   FP |   FN |   TP |   precision |   recall |     F1 |   INR |
|-------------|------|------|------|------|-------------|----------|--------|-------|
|      0.2000 |  658 |   57 |   51 |   34 |      0.3736 |   0.4000 | 0.3864 |  6975 |
|      0.3000 |  699 |   16 |   57 |   28 |      0.6364 |   0.3294 | 0.4341 |  7080 |
|      0.4000 |  712 |    3 |   65 |   20 |      0.8696 |   0.2353 | 0.3704 |  7845 |
|      0.5000 |  713 |    2 |   67 |   18 |      0.9000 |   0.2118 | 0.3429 |  8070 |

Each false alarm costs INR 15 and each missed request INR 120.
**RISK_THRESHOLD = 0.2** minimises cost among these four cutoffs.
Selecting it on this test set makes the reported operating cost optimistic
and a fresh time window is needed to estimate future savings.

### Review of the change at the same cutoff

| candidate        |   TN |   FP |   FN |   TP |   precision |   recall |     F1 |   INR |
|------------------|------|------|------|------|-------------|----------|--------|-------|
| Tuned XGBoost    |  655 |   60 |   48 |   37 |      0.3814 |   0.4353 | 0.4066 |  6660 |
| Compact logistic |  658 |   57 |   51 |   34 |      0.3736 |   0.4000 | 0.3864 |  6975 |

The previous v2 used tuned XGBoost. The table above applies the selected
cutoff to both models for reporting only. The compact model generates fewer
false alarms but misses more requests. Ranking by training-fold ROC AUC
does not guarantee lower cost at a particular operating point.

## Regularisation and interpretation

At alpha 5 with liblinear on standardised inputs, L2 has 0 exact zeros
and L1 has 17. L1 removes order_value_inr, delivery_distance_km, promised_eta_min, actual_delivery_min, customer_age, customer_tenure_days, order_dayofweek, delay_ratio, membership_level_code, cuisine_category_North Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, segment_Newcomers, segment_Regulars, distance_band_medium, distance_band_long.
With correlated or complementary dummies an exact zero can mean another column
carries equivalent information.

Baseline forest OOB accuracy is 0.9041.

| feature              |   impurity |
|----------------------|------------|
| delay_ratio          |     0.1098 |
| delay_min            |     0.0998 |
| actual_delivery_min  |     0.0881 |
| value_per_item       |     0.0558 |
| customer_tenure_days |     0.0536 |
| order_value_inr      |     0.0531 |
| delivery_distance_km |     0.0529 |
| avg_order_value_inr  |     0.0520 |
| restaurant_rating    |     0.0516 |
| promised_eta_min     |     0.0454 |

Delay measures a broken promise and low restaurant ratings can indicate service failures.
Delay, delay ratio and actual duration share information, so importance can split across them.

### Same ten features after permutation

| feature              |   AUC drop |      SD |
|----------------------|------------|---------|
| delay_ratio          |    0.03799 | 0.01676 |
| delay_min            |    0.02393 | 0.01787 |
| actual_delivery_min  |    0.01562 | 0.01060 |
| value_per_item       |   -0.01075 | 0.00939 |
| customer_tenure_days |    0.00046 | 0.00509 |
| order_value_inr      |   -0.00622 | 0.00814 |
| delivery_distance_km |   -0.00784 | 0.00837 |
| avg_order_value_inr  |   -0.00672 | 0.00629 |
| restaurant_rating    |    0.03284 | 0.01163 |
| promised_eta_min     |   -0.00516 | 0.00938 |

Mean loss of test ROC AUC across ten permutations per column, for reporting only.
No clear incremental signal by a one-SD heuristic (drop ≤ SD) for value_per_item, customer_tenure_days, order_value_inr, delivery_distance_km, avg_order_value_inr, promised_eta_min.
This is descriptive. Correlated inputs can mask useful predictors and impurity
can reward continuous noise because it offers many possible split points.


## City tier audit at 0.2

| tier   |   orders |   positives |   flagged |   recall |   precision |    FPR |
|--------|----------|-------------|-----------|----------|-------------|--------|
| Metro  |      634 |          67 |    0.1057 |   0.3881 |      0.3881 | 0.0723 |
| Tier-2 |      166 |          18 |    0.1446 |   0.4444 |      0.3333 | 0.1081 |

| metric    |   absolute gap | within 5 pp   |
|-----------|----------------|---------------|
| flagged   |         0.0389 | yes           |
| recall    |         0.0564 | no            |
| precision |         0.0547 | no            |
| FPR       |         0.0358 | yes           |

Flagged share measures demographic parity. Equalized odds compares recall and
false positive rate (FPR). Precision separately describes how often a flag is right.
Treat gaps up to five percentage points as provisionally acceptable for outreach.
Larger gaps warrant investigation. Tier-2 has few positives, so these estimates
are indicative only. Collect more Tier-2 outcomes and test reweighting by tier
and outcome in training, then verify gaps and costs on a later validation slice.
No score authorises rejection.
