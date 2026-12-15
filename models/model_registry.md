# Refund model registry

| file         | training source                 | model            | settings                                  |    AUC |   F1 at 0.5 | date       |
|--------------|---------------------------------|------------------|-------------------------------------------|--------|-------------|------------|
| model_v1.pkl | data/processed/orders_model.csv | Logistic         | liblinear, L2, alpha=5                    | 0.7926 |      0.3429 | 2026-12-15 |
| model_v2.pkl | data/processed/orders_model.csv | Compact logistic | liblinear, L2, alpha=5, 11 service inputs | 0.7930 |      0.3429 | 2026-12-15 |

Both versions use the same 80% training partition. v1 compares the three original full-feature baselines. v2 also considers the compact feature set and both tree searches.
