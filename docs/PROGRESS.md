# Progress

## Status (2026-11-09)
Built end to end and public at github.com/luongducthangDS/demand-forecasting.

- Last full run (3,808 s): XGBoost WAPE 0.113 (served), LightGBM tuned 0.114, seasonal naive 0.189, MA28 0.231. Details in `docs/BENCHMARK.md`.
- Verified: `pytest` 6 passed (leakage perturbation test included), uvicorn local, `docker compose up --build` with PostgreSQL including `/actuals` → `/monitoring`.
- API ~36 ms p50 per live 14-day inference including the Postgres write (local CPU).

## 2026-12-11 (night run)
- Added `window_z_table` (replenish.py): per-window-length empirical quantiles of standardised summed backtest errors; `train.py` writes `artifacts/window_z.json`, `api.py` loads it (fallback σ·√days if absent). Safety stock and stockout risk use it. Retrained on real data (data from the HF mirror via `python -m forecast.data`, 834 s): `report.json`/`BENCHMARK.md` unchanged (deterministic). Measured p95 multiplier vs normal σ·√days: 1.07× (1 day), 1.24× (3), 1.72× (9 = 2+7 protection), 2.04× (14). Safety stock was understated by up to 2× before. Not yet checked: out-of-sample calibration of the empirical quantiles.

- Holiday features: `days_to_hol` / `days_from_hol` (distance to nearest national holiday, capped at 30; `holiday_distance` in data.py, test added). Retrained (840 s). XGBoost WAPE 0.1129 → 0.1129 (unchanged, still served); LightGBM default 0.1155 → 0.1146, tuned 0.1153 → 0.1143; holiday-day WAPE 0.1819 → 0.1795, normal 0.1116 → 0.1117. Conclusion: tiny gain on holidays, the gap (≈ +61 %) remains. `pytest` 7 passed.

- CI: added `.github/workflows/ci.yml` (py3.11, `pip install -r requirements.txt`, pytest without test_api). Local equivalent verified: 7 passed. The workflow itself has not run on GitHub yet; requirements install on ubuntu is untested.

- Held-out check (2026-12-12, `python -m forecast.heldout`, leave-one-fold-out; σ and z-table from 3 folds, coverage on the 4th, mean of 4 rotations, ~1,700 series per fold). Coverage of the window error sum at nominal 0.95: sqrt rule 0.932 (1 day), 0.824 (7), 0.800 (9 = 2+7 protection), 0.749 (14); empirical 0.945, 0.932, 0.927, 0.925. At nominal 0.90, 9 days: 0.733 vs 0.884. Empirical is much closer but still ~2-3 pts under nominal for long windows, and fold 2 is worst (14 days: 0.856 at 0.95, 0.787 at 0.90). Backtest is only 4 folds, so the spread across folds is large. `pytest` 8 passed.

- Tests for `replenish.py` (2026-12-12): `tests/test_replenish.py`, 6 tests, synthetic, no model. They exposed a bug: with an empirical z_table, `stockout_risk_before_delivery` was capped at 0.5 whenever stock position < expected lead-time demand (table only covers levels ≥ 0.5, `np.interp` clamped). Example: position 15 vs demand 20, σ 3: risk 0.5 with table vs 0.8807 with the normal rule. Fix: below the table's median use the normal cdf. Effect on the served API not re-measured on real data (needs `window_z.json`). `pytest` 14 passed.

- Holiday gap breakdown (2026-12-12, `python -m forecast.holiday_gap`): the 4 backtest folds (2017-06-21…08-15) contain a single national-holiday date, 2017-08-11 (Friday, Transfer of Primer Grito). The "holiday WAPE 0.179 vs normal 0.112" is therefore one day, not a holiday pattern. On that day the model over-forecasts by +8.4 % in total. By family (WAPE hol / normal): GROCERY I 0.174 / 0.086, BEVERAGES 0.209 / 0.126, POULTRY 0.223 / 0.101 (bias +18.7 %), CLEANING bias +22.2 %, HOME CARE bias +17.0 %; PERSONAL CARE has no gap (0.134 / 0.137). Normal-day WAPE by weekday is 0.101-0.124, so Friday alone does not explain it (normal Friday 0.117). Not done: new local/regional features (already in the feature set) or retraining; with n=1 day any change could not be validated.

## 2026-12-19 (night run, S0 partial)
- API: `/healthz`; `DEMO_MODE=1` stops prediction logging and makes `/actuals` return 403; `/series/{s}/{f}` returns per-day `lo`/`hi` (80 % band = forecast ± z·σ, z = empirical 1-day quantile at 0.90, symmetric, clipped at 0; coverage of this band NOT measured). Chart.js 4.4.1 (MIT, from jsdelivr npm) vendored as `forecast/chart.umd.min.js`, served at `/chart.js` (cdnjs was blocked in the test browser).
- Dashboard: Vietnamese, demo banner, band shaded, replenishment runs on load with on-hand defaulted to the 7-day forecast, mobile CSS. Playwright at 390 px: no console errors/warnings, no horizontal scroll; screenshot `docs/img/dashboard-390.png`.
- Dockerfile reads `$PORT`, healthcheck `/healthz`. Docker daemon unavailable here: image NOT built, container RAM NOT measured. Local uvicorn working set 298 MB (Windows) after a few requests.
- Open: (1) `artifacts/model.*` is gitignored, so a cloud build from git has no model; user must decide (release asset download, git LFS, or committing the 46 MB model.json against RULES.md). (2) build image and measure `docker run --memory=512m`. (3) real deploy. (4) startup copies history tables into SQLite each boot (time on 0.1 CPU unmeasured). `pytest` 16 passed + test_api 2 passed.

## 2026-12-19 (night run 2, S0: RAM in docker)
- Built the image (Docker daemon was up this time) and ran it with `--memory=512m --memory-swap=512m`, artifacts mounted read-only, `DEMO_MODE=1`, `DATABASE_URL=sqlite:////tmp/f.db`. **With `model.json` the container was OOM-killed at startup** (same without a CPU cap); the same container with a 2 GB cap peaked at 640 MiB. Cause: `XGBRegressor.load_model` of the 46 MB JSON costs ~455 MB; UBJ (33 MB) costs ~104 MB (RSS in-container: 641 vs 290 MB right after load).
- Fix: `save_model` writes `model.ubj`; `load_model`/`model_path` prefer `.txt` > `.ubj` > legacy `.json`. Test `test_xgboost_model_roundtrip_ubj_and_legacy_json`. The `model.ubj` used below was converted from the existing `model.json` (not retrained; `train.py` itself not re-run).
- After fix, 512 MiB cap: cgroup peak 322 MiB (no CPU cap), 328 MiB (`--cpus=0.1`), no OOM; `/healthz` up after 3 s / 36 s; `/series/1/GROCERY I` 49 ms / 224 ms. Not measured: the real Render host (0.1 CPU is only an approximation), a cold build from git (no model in git).
- `pytest` 17 passed (without test_api). test_api also passes (19 total).
- Still open for S0: model into the image (user decision, see above), real deploy.

## 2026-12-25 (night run)
- Coverage of the dashboard 80 % band was unmeasured; now `python -m forecast.heldout` also prints it (leave-one-fold-out, ~23.8k series-days per fold, daily, band clipped at 0 like api.py). Mean of 4 folds: 0.8215 with the empirical 1-day z (~1.28-1.34), 0.8153 with normal z 1.2816; per fold 0.805-0.852 (empirical). Band is slightly conservative, no API change. Caveat: 4 folds, all June-August 2017. `tests/test_heldout.py` added.
- Startup copy measured (2026-12-25, local CPU, fresh SQLite): `publish_artifacts()` 5.4 s for 213,840 history rows + backtest + stats; `import forecast.api` 7.0 s. On Render's 0.1 CPU it is probably much longer (not measured, scaling is a guess). Not optimised: Render's disk is ephemeral so the copy is needed every boot.

## Known weaknesses
- Empirical window quantiles are slightly under-covering out of sample for windows ≥ 7 days (0.925-0.932 at nominal 0.95); only 4 folds.
- Error on the one national-holiday day in the backtest (2017-08-11) is ~61 % higher than on normal days (0.179 vs 0.112); n=1 day, so holiday handling is effectively unmeasured.
- Optuna improved LightGBM by only 0.2 %; XGBoost (hand-set parameters) won the backtest.
- Live window 2017-08-16…08-29 has no public actuals; live accuracy only from posted `/actuals`.

## Next step
Push and confirm the CI run is green; then next open item in `TASKS.md`.
