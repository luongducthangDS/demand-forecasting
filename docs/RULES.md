# Rules

## Invariants (never remove)
- No feature may read sales newer than t−14: every sales lag and rolling window is built on the t−14 series. `tests/test_core.py` perturbs all data after a cutoff and asserts features before cutoff+14 are unchanged; it must keep passing.
- Oil price is lagged 14 days (`oil.csv` holds future prices). Promotions may be used at t because they are scheduled in advance.
- Hyperparameter tuning uses only the window 2017-06-07…06-20, before every backtest window.
- The served model is whichever wins the backtest; don't hard-code a model choice.
- `api.py` restores the category dtype after Parquet load (`store_nbr`, `cluster`); don't remove it.
- MLflow uses the sqlite URI (`sqlite:///mlflow.db`); MLflow 3 refuses the file store.

## Conventions
- Use this folder's `.venv`; the shell's default `python` is DocuMindAI's venv.
- Numbers in README/docs come from `artifacts/report.json` or `docs/BENCHMARK.md`, never estimates.
- Don't run CPU-heavy jobs while training (OpenMP oversubscription made one Optuna trial go from 12 s to 33 min).

## The AI must never
- Commit `data/raw/`, `artifacts/model.*` or `mlflow.db`.
- Change the backtest windows to make a model look better.
- Push without the user's go-ahead.
