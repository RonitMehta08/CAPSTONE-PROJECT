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
| Service logistic |      0.7222 |   0.3059 | 0.4298 |     0.8013 |      0.7819 |    0.7807 |  0.0255 | 0.0012 | limited evidence |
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
| Service logistic |  705 |   10 |   59 |   26 |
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
baselines and **Service logistic** across all seven candidates for v2. The service
logistic search used Service, lbfgs, L2 alpha=5, segment scale=0.1, positive weight=2.0. See risk_validation.md for all
training-only combinations. The first six models had already been published.
Only the training folds determined the revised winner.
An independent future cohort would give a stronger estimate of generalisation.

## What the scores mean for care

### Training-fold ROC AUC

|   fold |   Logistic |   Forest |   XGBoost |   Compact logistic |   Service logistic |   Tuned forest |   Tuned XGBoost |
|--------|------------|----------|-----------|--------------------|--------------------|----------------|-----------------|
|      1 |     0.7836 |   0.7634 |    0.7392 |             0.8059 |             0.8018 |         0.7855 |          0.8022 |
|      2 |     0.7700 |   0.7314 |    0.7068 |             0.7770 |             0.7783 |         0.7901 |          0.7829 |
|      3 |     0.7147 |   0.7225 |    0.7044 |             0.7264 |             0.7329 |         0.7098 |          0.7179 |
|      4 |     0.7821 |   0.7336 |    0.6990 |             0.7865 |             0.8017 |         0.7893 |          0.7935 |
|      5 |     0.7725 |   0.7222 |    0.7325 |             0.7901 |             0.7888 |         0.7477 |          0.7731 |

The previous compact model used signed delay, rating, item count, tenure, payment
indicators and segment indicators. The new search allows late-only minutes,
a large-basket indicator and different penalties on segment effects.
The service model's mean advantage over compact logistic is
0.0035.
It leads on 3 of five folds.
The separate customer-disjoint check in risk_validation.md repeats the full
logistic search inside each outer fold to assess sensitivity to selection.

### Test ranking and probability quality

| candidate        |   average precision |   Brier score |
|------------------|---------------------|---------------|
| Logistic         |              0.4670 |        0.0739 |
| Forest           |              0.4536 |        0.0768 |
| XGBoost          |              0.3924 |        0.0834 |
| Compact logistic |              0.4812 |        0.0731 |
| Service logistic |              0.4841 |        0.0791 |
| Tuned forest     |              0.4464 |        0.0782 |
| Tuned XGBoost    |              0.4750 |        0.0735 |

Average precision summarises the precision–recall curve. The no-skill reference
is the positive fraction (0.1062). Brier score is the mean squared probability
error, where lower is better. Neither measure changed model selection.

The selected model's test ROC AUC has an approximate 95% percentile interval
of **0.7514 to 0.8478** from 1,000 stratified bootstrap samples (seed 42).
Each resample keeps 85 positives and 715 negatives.
This treats orders as independent and holds the model fixed. Repeated customers,
model selection and future drift introduce uncertainty outside this interval.

### Service logistic coefficients

| standardised input   |   coefficient |
|----------------------|---------------|
| late_minutes         |        1.0802 |
| restaurant_rating    |       -0.4508 |
| segment_Regulars     |       -0.3587 |
| segment_Big baskets  |        0.3408 |
| large_basket         |        0.1796 |
| segment_Newcomers    |        0.1060 |

Coefficients describe changes in weighted log odds per transformed unit.
After standardisation each segment column is multiplied by 0.1.
Changing segments switches two indicators. The positive class has weight
2.0, so its probability output is a weighted score for
triage and can overstate the actual chance of a refund. A higher recall can
come with more false alarms and higher Brier error.


## Operating cost

|   threshold |   TN |   FP |   FN |   TP |   precision |   recall |     F1 |   INR |
|-------------|------|------|------|------|-------------|----------|--------|-------|
|      0.2000 |  546 |  169 |   29 |   56 |      0.2489 |   0.6588 | 0.3613 |  6015 |
|      0.3000 |  643 |   72 |   44 |   41 |      0.3628 |   0.4824 | 0.4141 |  6360 |
|      0.4000 |  685 |   30 |   56 |   29 |      0.4915 |   0.3412 | 0.4028 |  7170 |
|      0.5000 |  705 |   10 |   59 |   26 |      0.7222 |   0.3059 | 0.4298 |  7230 |

Each false alarm costs INR 15 and each missed request INR 120.
**RISK_THRESHOLD = 0.2** minimises cost among these four cutoffs.
Selecting it on this test set makes the reported operating cost optimistic
and a fresh time window is needed to estimate future savings.

### Review of the change at the same cutoff

| candidate        |   TN |   FP |   FN |   TP |   precision |   recall |     F1 |   INR |
|------------------|------|------|------|------|-------------|----------|--------|-------|
| Tuned XGBoost    |  655 |   60 |   48 |   37 |      0.3814 |   0.4353 | 0.4066 |  6660 |
| Compact logistic |  658 |   57 |   51 |   34 |      0.3736 |   0.4000 | 0.3864 |  6975 |
| Service logistic |  546 |  169 |   29 |   56 |      0.2489 |   0.6588 | 0.3613 |  6015 |

The previous v2 used compact logistic regression at 0.20. This table applies
the new cutoff to all three models for reporting only. Ranking by training-fold
ROC AUC does not guarantee lower cost at a particular operating point.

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
| Metro  |      634 |          67 |    0.2524 |   0.6119 |      0.2562 | 0.2099 |
| Tier-2 |      166 |          18 |    0.3916 |   0.8333 |      0.2308 | 0.3378 |

| metric    |   absolute gap | within 5 pp   |
|-----------|----------------|---------------|
| flagged   |         0.1392 | no            |
| recall    |         0.2214 | no            |
| precision |         0.0255 | yes           |
| FPR       |         0.1280 | no            |

Flagged share measures demographic parity. Equalized odds compares recall and
false positive rate (FPR). Precision separately describes how often a flag is right.
Treat gaps up to five percentage points as provisionally acceptable for outreach.
Larger gaps warrant investigation. Tier-2 has few positives, so these estimates
are indicative only. Collect more Tier-2 outcomes and test reweighting by tier
and outcome in training, then verify gaps and costs on a later validation slice.
No score authorises rejection.
