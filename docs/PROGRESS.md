# Progress

## Status (2026-11-09)
Built end to end and public at github.com/luongducthangDS/demand-forecasting.

- Last full run (3,808 s): XGBoost WAPE 0.113 (served), LightGBM tuned 0.115, seasonal naive 0.190, MA28 0.231. Details in `docs/BENCHMARK.md`.
- Verified: `pytest` 6 passed (leakage perturbation test included), uvicorn local, `docker compose up --build` with PostgreSQL including `/actuals` → `/monitoring`.
- API ~36 ms p50 per live 14-day inference including the Postgres write (local CPU).

## 2026-12-11 (night run)
- Added `window_z_table` (replenish.py): per-window-length empirical quantiles of standardised summed backtest errors; `train.py` writes `artifacts/window_z.json`, `api.py` loads it (fallback σ·√days if absent). Safety stock and stockout risk use it. Retrained on real data (data from the HF mirror via `python -m forecast.data`, 834 s): `report.json`/`BENCHMARK.md` unchanged (deterministic). Measured p95 multiplier vs normal σ·√days: 1.07× (1 day), 1.24× (3), 1.72× (9 = 2+7 protection), 2.04× (14). Safety stock was understated by up to 2× before. Not yet checked: out-of-sample calibration of the empirical quantiles.

## Known weaknesses
- Empirical window quantiles are in-sample on 4 backtest folds (no held-out check).
- Error on national holidays is 63 % higher than on normal days.
- Optuna improved LightGBM by only 0.2 %; XGBoost (hand-set parameters) won the backtest.
- Live window 2017-08-16…08-29 has no public actuals; live accuracy only from posted `/actuals`.

## Next step
Top unchecked item in `TASKS.md` (holiday features).
