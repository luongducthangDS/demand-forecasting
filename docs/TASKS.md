# Tasks

## Done (2026-11-09)
- [x] Data pipeline, leakage-safe features, baselines
- [x] Optuna + rolling backtest + refit, SHAP, MLflow
- [x] FastAPI, PostgreSQL logging, replenishment, monitoring, dashboard, Docker compose
- [x] Public repo

## Next (top to bottom)
- [ ] Safety stock from the empirical quantile of backtest errors summed over the protection window (replace σ·√days)
- [ ] Holiday features: days to/from holiday, holiday × family (holiday WAPE 0.182 vs 0.112 on normal days)
- [ ] CI workflow running `pytest` (none yet) (unverified: not checked whether tests need downloaded data)
