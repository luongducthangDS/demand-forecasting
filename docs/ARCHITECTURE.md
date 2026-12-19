# Architecture

## Stack
Python 3.11 · pandas/pyarrow · LightGBM + XGBoost · Optuna · SHAP (native `pred_contrib`) · MLflow (sqlite store) · FastAPI · PostgreSQL (docker compose) · Chart.js dashboard · pytest · Docker.

## Folders
```
forecast/data.py        download HF mirror of Kaggle "Store Sales" → data/raw/ (gitignored); daily grid, holidays, oil, stores
forecast/features.py    direct 14-day features: every sales lag ≥ 14, rolling stats on the t−14 series, oil lagged 14, promo, calendar
forecast/backtest.py    rolling-origin backtest (4 origins × 14 days), metrics (MAE, RMSE, WAPE, bias)
forecast/train.py       Optuna on a window before all test windows → backtest → refit winner → artifacts/, MLflow, docs/BENCHMARK.md
forecast/replenish.py   safety stock (σ·√days), order-up-to, stockout probability, days of cover
forecast/api.py         FastAPI: /forecast, /replenishment, /actuals, /monitoring, /series, / (dashboard)
forecast/dashboard.html single-page dashboard (Chart.js)
artifacts/              model.ubj (gitignored, 32 MB; older runs: model.json, still loadable), report.json, shap_importance.png
tests/test_core.py      leakage perturbation test, baselines; tests/test_api.py
```

## Data flow
```
data/raw/*.csv → data.py → features.py → train.py ──► artifacts/model.json + MLflow + BENCHMARK.md
                                                   └► PostgreSQL: history, backtest
request → api.py → features at origin → model → prediction_log (Postgres) → dashboard / replenishment
POST /actuals → actuals table → /monitoring: live WAPE vs backtest WAPE, drift alert at 1.25×
```
