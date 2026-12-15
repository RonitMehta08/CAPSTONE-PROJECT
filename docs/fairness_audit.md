# City-tier mitigation check

## Can the training partition reproduce the stored model?

The fixed stratified split yields 3,200 training orders from
994 customers. After splitting, this script uses only those
training rows. Repeating the 51-configuration logistic
search with seed 42 gives mean CV AUC **0.780695**.
The winning design is Service, with L2 alpha 5, segment scale 0.1
and positive weight 2.0. The largest absolute difference in training
scores against the stored v2 pipeline is 0.

This verifies reproducibility. Earlier holdout results had already been seen.
Replaying selection cannot turn that same holdout into a fresh sample.

## Test one change without altering the deployed rule

Keep the selected feature set, regularisation, positive class weight and
cutoff 0.20 fixed. In five outer folds, keep all orders of a customer
together. Each order contributes one prediction from a model fitted on other
customers. Both versions fit their scalers only on the fitting side.

In each fitting fold, multiply the existing class weights by the expected size
of the tier/outcome cell under independence divided by its observed size.
For a cell with n orders, the extra weight is **tier count × outcome count /
(fold size × n)**. No tier-specific decision cutoff is used.
The saved model and the official 800-order evaluation remain unchanged.

| method     | tier   |   orders |   positives |   TP |   FP |   FN |   flagged |   recall |   precision |    FPR |   INR |
|------------|--------|----------|-------------|------|------|------|-----------|----------|-------------|--------|-------|
| Current    | Metro  |     2549 |         253 |  149 |  447 |  104 |    0.2338 |   0.5889 |      0.2500 | 0.1947 | 19185 |
| Current    | Tier-2 |      651 |          89 |   68 |  221 |   21 |    0.4439 |   0.7640 |      0.2353 | 0.3932 |  5835 |
| Reweighted | Metro  |     2549 |         253 |  149 |  449 |  104 |    0.2346 |   0.5889 |      0.2492 | 0.1956 | 19215 |
| Reweighted | Tier-2 |      651 |          89 |   68 |  220 |   21 |    0.4424 |   0.7640 |      0.2361 | 0.3915 |  5820 |

### Absolute gaps in percentage points

| method     |   flagged |   recall |   precision |     FPR |   total INR |
|------------|-----------|----------|-------------|---------|-------------|
| Current    |   21.0115 |  17.5112 |      1.4706 | 19.8552 |       25020 |
| Reweighted |   20.7795 |  17.5112 |      1.3053 | 19.5902 |       25035 |

Reweighting changes the recall gap by +0.00 percentage points,
the false positive rate gap by -0.27 points and total cost by
INR +15. Negative changes mean smaller gaps or lower cost.
The cost uses INR 15 per false alarm and INR 120 per miss.

These are diagnostics of a fixed configuration chosen on the training partition.
The separate nested search in risk_validation.md refits the search inside each
outer fold. Full-population cleaning and segmentation are shared simplifications.
Differences in delay exposure can persist even when the training prevalence is
equalised. Keep human review and collect mature outcomes in a later period
before deciding whether a mitigation is appropriate.

## Separate check of compensation by tier

For each training order, compare the P01 tool output to the expected amount
derived from the actual and promised times. A delay of 30–59 minutes earns
INR 50 and a delay of 60 minutes or more earns INR 100.

| tier   |   orders |   INR 0 |   INR 50 |   INR 100 |   errors |
|--------|----------|---------|----------|-----------|----------|
| Metro  |     2549 |    2384 |      122 |        43 |        0 |
| Tier-2 |      651 |     540 |      102 |         9 |        0 |

The tool uses no score or tier input to set the amount. Correct credits
do not resolve disparities in which orders are flagged for outreach.
