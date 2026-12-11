# Tasks

## Done (2026-11-09)
- [x] Data pipeline, leakage-safe features, baselines
- [x] Optuna + rolling backtest + refit, SHAP, MLflow
- [x] FastAPI, PostgreSQL logging, replenishment, monitoring, dashboard, Docker compose
- [x] Public repo

## Next (top to bottom)
- [x] Safety stock from the empirical quantile of backtest errors summed over the protection window (code + synthetic test done 2026-12-11; needs `python -m forecast.train` to produce `artifacts/window_z.json`, until then API falls back to σ·√days)
- [ ] Retrain with data, check `window_z.json` ratio vs σ·√days, update README caveat (line ~95) with the measured number
- [ ] Holiday features: days to/from holiday, holiday × family (holiday WAPE 0.182 vs 0.112 on normal days)
- [ ] CI workflow running `pytest` (none yet) (unverified: not checked whether tests need downloaded data)
