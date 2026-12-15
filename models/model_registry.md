# Refund model registry

| file         | training source                 | model            | settings                                                           |    AUC |   F1 at 0.5 | date       |
|--------------|---------------------------------|------------------|--------------------------------------------------------------------|--------|-------------|------------|
| model_v1.pkl | data/processed/orders_model.csv | Logistic         | liblinear, L2, alpha=5                                             | 0.7926 |      0.3429 | 2026-12-15 |
| model_v2.pkl | data/processed/orders_model.csv | Service logistic | Service, lbfgs, L2 alpha=5, segment scale=0.1, positive weight=2.0 | 0.8013 |      0.4298 | 2026-12-15 |

Both versions use the same 80% training partition. v1 compares the three original full-feature baselines. v2 also considers compact logistic, the service logistic search and both tree searches.
