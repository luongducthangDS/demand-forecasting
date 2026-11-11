# Progress

## Status (2026-11-09)
Built end to end and public at github.com/luongducthangDS/demand-forecasting.

- Last full run (3,808 s): XGBoost WAPE 0.113 (served), LightGBM tuned 0.115, seasonal naive 0.190, MA28 0.231. Details in `docs/BENCHMARK.md`.
- Verified: `pytest` 6 passed (leakage perturbation test included), uvicorn local, `docker compose up --build` with PostgreSQL including `/actuals` → `/monitoring`.
- API ~36 ms p50 per live 14-day inference including the Postgres write (local CPU).

## Known weaknesses
- Safety stock assumes independent daily errors, so risk is understated.
- Error on national holidays is 63 % higher than on normal days.
- Optuna improved LightGBM by only 0.2 %; XGBoost (hand-set parameters) won the backtest.
- Live window 2017-08-16…08-29 has no public actuals; live accuracy only from posted `/actuals`.

## Next step
Top unchecked item in `TASKS.md`: empirical safety stock.
