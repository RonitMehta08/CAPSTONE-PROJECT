# Refund model registry

| file         | training source                 | model         | settings                                                                        |    AUC |   F1 at 0.5 | date       |
|--------------|---------------------------------|---------------|---------------------------------------------------------------------------------|--------|-------------|------------|
| model_v1.pkl | data/processed/orders_model.csv | Logistic      | liblinear, L2, alpha=5                                                          | 0.7926 |      0.3429 | 2026-12-15 |
| model_v2.pkl | data/processed/orders_model.csv | Tuned XGBoost | {'subsample': 0.8, 'min_child_weight': 5, 'max_depth': 1, 'learning_rate': 0.1} | 0.7974 |      0.3462 | 2026-12-15 |

Both versions use the 80% training partition. The baseline may retain first place after tuning.
