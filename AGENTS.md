# demand-forecasting: agent notes

Project 01 in the AI Engineer portfolio roadmap. Repo: https://github.com/luongducthangDS/demand-forecasting.

Read first: [docs/RULES.md](docs/RULES.md) > [docs/PRD.md](docs/PRD.md) > [ARCHITECTURE](docs/ARCHITECTURE.md), [DESIGN](docs/DESIGN.md), [TASKS](docs/TASKS.md), [PROGRESS](docs/PROGRESS.md).

## State (2026-11-11)
- Built end to end 2026-11-09: XGBoost WAPE 0.113 vs MA28 0.231, API + Postgres + dashboard verified. Details in `docs/PROGRESS.md`.
- CI workflow added 2026-12-11; from 2027-01-02 it runs all tests and `test_api` skips itself when `artifacts/model.*` is missing; `docs/TASKS.md` has no open items. Holiday-distance features added 2026-12-11, no overall gain. Held-out window-quantile check done 2026-12-12 (`python -m forecast.heldout`). Holiday-gap breakdown 2026-12-12 (`python -m forecast.holiday_gap`): backtest has only 1 national-holiday day, so the gap is not a measurable pattern.
- `python -m forecast.data` downloads data into `data/raw/`; `python -m forecast.train` must run before the API or Docker (model files are gitignored).
- 2026-12-19: S0 partly done (demo mode, `/healthz`, interval band, VN dashboard, `$PORT`); remaining: docker RAM measure, model in image, deploy. See PROGRESS.

## Gotchas
- Use `.venv` in this folder. The shell's default `python` is DocuMindAI's venv; 4 packages were once installed there by mistake and uninstalled, dependencies (numba, llvmlite…) may remain.
- Don't run anything CPU-heavy while training (OpenMP oversubscription).
- Parquet drops the category dtype on int columns; `api.py` restores it at load.
- MLflow: `mlflow ui --backend-store-uri sqlite:///mlflow.db` from this folder.
