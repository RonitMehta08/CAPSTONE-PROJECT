# Training-only checks for refund risk

The original 80% partition contains 3,200 orders and 342 refund requests.
No holdout outcomes enter this search. The existing 800-order results had been
published before this experiment, so the holdout is a repeat benchmark.

## Feature and weight search

51 combinations use the same five stratified folds, seed 42, and mean ROC AUC.
The best training result is **0.780695** with Service, lbfgs, L2 alpha=5, segment scale=0.1, positive weight=2.0.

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

| method        |   mean AUC |   AUC SD |   recall |   precision |   checks |   cost INR |   Brier |
|---------------|------------|----------|----------|-------------|----------|------------|---------|
| Compact       |    0.77749 |  0.03867 |  0.42982 |     0.38482 |      382 |      26925 | 0.07841 |
| Nested search |    0.77943 |  0.03611 |  0.52924 |     0.27549 |      657 |      26460 | 0.08210 |

AUC is the mean over outer folds. Recall, precision and cost pool predictions at
0.20, the existing operating point, without optimising it here. A lower Brier
score means smaller probability errors. Checks count all flagged orders.

|   fold | method        |   orders |   positives |     AUC |   TP |   FP |   FN |   Brier | inner choice (design / alpha / scale / weight)   |
|--------|---------------|----------|-------------|---------|------|------|------|---------|--------------------------------------------------|
|      1 | Compact       |      640 |          68 | 0.82499 |   32 |   56 |   36 | 0.07574 | fixed                                            |
|      1 | Nested search |      640 |          68 | 0.82611 |   28 |   44 |   40 | 0.07575 | Service / 5 / 0.25 / 1.0                         |
|      2 | Compact       |      640 |          69 | 0.81401 |   33 |   42 |   36 | 0.07560 | fixed                                            |
|      2 | Nested search |      640 |          69 | 0.81308 |   48 |  138 |   21 | 0.08037 | Service / 5 / 0.1 / 2.0                          |
|      3 | Compact       |      640 |          68 | 0.72316 |   27 |   54 |   41 | 0.08245 | fixed                                            |
|      3 | Nested search |      640 |          68 | 0.73366 |   35 |  126 |   33 | 0.08809 | Service / 5 / 0.05 / 2.0                         |
|      4 | Compact       |      641 |          69 | 0.77835 |   32 |   31 |   37 | 0.07591 | fixed                                            |
|      4 | Nested search |      641 |          69 | 0.77820 |   29 |   19 |   40 | 0.07610 | Service / 5 / 0.1 / 1.0                          |
|      5 | Compact       |      639 |          68 | 0.74694 |   23 |   52 |   45 | 0.08237 | fixed                                            |
|      5 | Nested search |      639 |          68 | 0.74611 |   41 |  149 |   27 | 0.09018 | Service / 5 / 0.05 / 2.0                         |

## Complete inner search on the training partition

| design            |   alpha |   segment scale |   positive weight |   CV AUC |       SD |
|-------------------|---------|-----------------|-------------------|----------|----------|
| Service           |       5 |        0.100000 |          2.000000 | 0.780695 | 0.025451 |
| Service           |       5 |        0.250000 |          2.000000 | 0.780674 | 0.025291 |
| Service           |       1 |        1.000000 |          2.000000 | 0.780618 | 0.025419 |
| Service           |      25 |        1.000000 |          2.000000 | 0.780604 | 0.025174 |
| Service           |       5 |        1.000000 |          2.000000 | 0.780573 | 0.025377 |
| Service           |       5 |        0.250000 |          1.500000 | 0.780488 | 0.025201 |
| Service           |       5 |        0.050000 |          2.000000 | 0.780459 | 0.025516 |
| Service           |       5 |        0.250000 |          1.000000 | 0.780380 | 0.025127 |
| Service           |       1 |        1.000000 |          1.500000 | 0.780377 | 0.025255 |
| Service           |       5 |        0.100000 |          1.500000 | 0.780376 | 0.025278 |
| Service           |       5 |        1.000000 |          1.500000 | 0.780311 | 0.025243 |
| Service           |       5 |        0.050000 |          1.500000 | 0.780295 | 0.025359 |
| Service           |      25 |        1.000000 |          1.500000 | 0.780200 | 0.025110 |
| Service           |       5 |        0.100000 |          1.000000 | 0.780185 | 0.025002 |
| Service           |     125 |        1.000000 |          2.000000 | 0.780148 | 0.024826 |
| Service           |     125 |        1.000000 |          1.500000 | 0.780139 | 0.024797 |
| Service           |       5 |        1.000000 |          1.000000 | 0.780132 | 0.025029 |
| Service           |       1 |        1.000000 |          1.000000 | 0.780122 | 0.025028 |
| Service           |       5 |        0.050000 |          1.000000 | 0.780120 | 0.025036 |
| Service           |      25 |        1.000000 |          1.000000 | 0.780109 | 0.024989 |
| Wallet            |       5 |        0.100000 |          2.000000 | 0.780054 | 0.025496 |
| Service           |     125 |        1.000000 |          1.000000 | 0.780006 | 0.025084 |
| Wallet            |       1 |        1.000000 |          2.000000 | 0.779983 | 0.025264 |
| Wallet            |       5 |        0.250000 |          1.500000 | 0.779976 | 0.025076 |
| Wallet            |       5 |        0.250000 |          2.000000 | 0.779972 | 0.025179 |
| Wallet            |       5 |        1.000000 |          2.000000 | 0.779948 | 0.025162 |
| Wallet            |       5 |        0.250000 |          1.000000 | 0.779913 | 0.025086 |
| Wallet            |       5 |        0.100000 |          1.500000 | 0.779884 | 0.025297 |
| Wallet            |      25 |        1.000000 |          2.000000 | 0.779862 | 0.025015 |
| Wallet            |       1 |        1.000000 |          1.500000 | 0.779785 | 0.024953 |
| Wallet            |       5 |        1.000000 |          1.500000 | 0.779713 | 0.024892 |
| Wallet            |       5 |        0.050000 |          2.000000 | 0.779705 | 0.025740 |
| Wallet            |      25 |        1.000000 |          1.500000 | 0.779673 | 0.024836 |
| Wallet            |       5 |        0.100000 |          1.000000 | 0.779666 | 0.025147 |
| Wallet            |       5 |        0.050000 |          1.500000 | 0.779557 | 0.025562 |
| Wallet            |       5 |        1.000000 |          1.000000 | 0.779461 | 0.024886 |
| Wallet            |       5 |        0.050000 |          1.000000 | 0.779458 | 0.025375 |
| Wallet            |       1 |        1.000000 |          1.000000 | 0.779435 | 0.024903 |
| Wallet            |     125 |        1.000000 |          2.000000 | 0.779304 | 0.024673 |
| Wallet            |     125 |        1.000000 |          1.000000 | 0.779295 | 0.024600 |
| Wallet            |      25 |        1.000000 |          1.000000 | 0.779285 | 0.024748 |
| Wallet            |     125 |        1.000000 |          1.500000 | 0.779213 | 0.024528 |
| Wallet and tenure |       5 |        1.000000 |          1.500000 | 0.778299 | 0.024740 |
| Wallet and tenure |       5 |        1.000000 |          2.000000 | 0.778280 | 0.024938 |
| Wallet and tenure |       5 |        1.000000 |          1.000000 | 0.778135 | 0.024574 |
| Compact           |       5 |        1.000000 |          2.000000 | 0.777609 | 0.027479 |
| All payments      |       5 |        1.000000 |          2.000000 | 0.777400 | 0.028310 |
| Compact           |       5 |        1.000000 |          1.500000 | 0.777373 | 0.027258 |
| All payments      |       5 |        1.000000 |          1.500000 | 0.777201 | 0.028241 |
| Compact           |       5 |        1.000000 |          1.000000 | 0.777067 | 0.027148 |
| All payments      |       5 |        1.000000 |          1.000000 | 0.776889 | 0.028198 |

Very similar scores can change order on fresh data. The candidate families were
explored on training folds before this diagnostic, so another independent cohort
is still needed to measure generalisation.
