# Progress

## Status (2026-11-09)
Built end to end and public at github.com/luongducthangDS/demand-forecasting.

- Last full run (3,808 s): XGBoost WAPE 0.113 (served), LightGBM tuned 0.115, seasonal naive 0.190, MA28 0.231. Details in `docs/BENCHMARK.md`.
- Verified: `pytest` 6 passed (leakage perturbation test included), uvicorn local, `docker compose up --build` with PostgreSQL including `/actuals` → `/monitoring`.
- API ~36 ms p50 per live 14-day inference including the Postgres write (local CPU).

## 2026-12-11 (night run)
- Added `window_z_table` (replenish.py): per-window-length empirical quantiles of standardised summed backtest errors; `train.py` writes `artifacts/window_z.json`, `api.py` loads it (fallback σ·√days if absent). Safety stock and stockout risk use it. Retrained on real data (data from the HF mirror via `python -m forecast.data`, 834 s): `report.json`/`BENCHMARK.md` unchanged (deterministic). Measured p95 multiplier vs normal σ·√days: 1.07× (1 day), 1.24× (3), 1.72× (9 = 2+7 protection), 2.04× (14). Safety stock was understated by up to 2× before. Not yet checked: out-of-sample calibration of the empirical quantiles.

- Holiday features: `days_to_hol` / `days_from_hol` (distance to nearest national holiday, capped at 30; `holiday_distance` in data.py, test added). Retrained (840 s). XGBoost WAPE 0.1129 → 0.1129 (unchanged, still served); LightGBM default 0.1155 → 0.1146, tuned 0.1153 → 0.1143; holiday-day WAPE 0.1819 → 0.1795, normal 0.1116 → 0.1117. Conclusion: tiny gain on holidays, the gap (≈ +61 %) remains. `pytest` 7 passed.

- CI: added `.github/workflows/ci.yml` (py3.11, `pip install -r requirements.txt`, pytest without test_api). Local equivalent verified: 7 passed. The workflow itself has not run on GitHub yet; requirements install on ubuntu is untested.

## Known weaknesses
- Empirical window quantiles are in-sample on 4 backtest folds (no held-out check).
- Error on national holidays is ~61 % higher than on normal days (0.179 vs 0.112) even with distance-to-holiday features.
- Optuna improved LightGBM by only 0.2 %; XGBoost (hand-set parameters) won the backtest.
- Live window 2017-08-16…08-29 has no public actuals; live accuracy only from posted `/actuals`.

## Next step
Push and confirm the CI run is green; then add new items to `TASKS.md` (e.g. held-out check of the empirical window quantiles).
