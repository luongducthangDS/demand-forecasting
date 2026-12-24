# Demand Forecasting: store × product family, 14 days ahead

Daily sales forecast for 54 stores × 33 product families (1,782 series) of Corporación Favorita (Ecuador),
used to flag stockout risk and propose order quantities. Covers the full ML lifecycle: data pipeline,
leakage-safe features, baselines, tuned gradient boosting, rolling-origin backtest, SHAP, MLflow tracking,
FastAPI inference, PostgreSQL logging, a dashboard and online accuracy monitoring.

## Dùng thử

**Demo cloud: https://demand-forecasting-demo.onrender.com** (Render free, ngủ sau 15 phút không dùng; lần mở đầu chờ khoảng 1 phút). Chọn cửa hàng và nhóm hàng, xem dự báo 14 ngày
kèm khoảng 80 %, rồi nhập tồn kho để nhận đề xuất nhập hàng. Giao diện tiếng Việt, dùng được ở 390 px, không cần khoá API,
không lưu dữ liệu người dùng (`DEMO_MODE=1`).

![Dashboard ở 390 px](docs/img/dashboard-390.png)

Triển khai: cùng một image chạy trên Render, Cloud Run, Koyeb, Railway (đọc `$PORT`, health check `/healthz`).
Đặt `DEMO_MODE=1`. Đo RAM trong container (`docker run --memory=512m --memory-swap=512m`, artifacts mount vào, `DEMO_MODE=1`, SQLite trong container):
đỉnh cgroup 322 MiB không giới hạn CPU, 328 MiB với `--cpus=0.1`; không bị OOM; `/healthz` sẵn sàng sau 3 s (không giới hạn CPU)
và 36 s (`--cpus=0.1`). Model lưu dạng `model.ubj`: nạp `model.json` cũ (46 MB) đỉnh ~640 MiB, vượt 512 MB và bị OOM-kill.
Image cần `artifacts/` (model gitignored): xem `docs/PROGRESS.md`.

## Results

Rolling-origin backtest, 4 origins × 14 days (2017-06-21 → 2017-08-15), 1,782 series, ~100k forecasts per model:

| Model | MAE | RMSE | WAPE | WAPE std (folds) | Bias |
|---|---|---|---|---|---|
| **XGBoost (served)** | **53.4** | **206.9** | **0.113** | 0.012 | −2.7% |
| LightGBM, Optuna-tuned | 54.6 | 210.4 | 0.115 | 0.013 | −1.8% |
| LightGBM, default | 54.7 | 209.9 | 0.116 | 0.011 | −2.4% |
| Seasonal naive (same weekday, last week) | 89.7 | 339.4 | 0.190 | 0.029 | +3.2% |
| Moving average 28 days | 109.4 | 379.7 | 0.231 | 0.020 | +1.8% |

- WAPE halves vs the moving average (−51%) and drops 40% vs seasonal naive.
- Optuna (15 trials on a separate window) improved LightGBM by only 0.2%: the features carry the model,
  not the hyperparameters. XGBoost won on the backtest, so the pipeline serves it; the choice is data-driven.
- Error is ~61% higher on national holidays (WAPE 0.179 vs 0.112); BEVERAGES, GROCERY I and CLEANING
  account for 61% of absolute error. Bias is slightly negative (under-forecast), the costly side for stockouts.
- Top SHAP drivers: 7-day rolling mean (as of t−14), lag 14, same-weekday mean, product family, promotions.
- API: ~36 ms p50 per live 14-day inference including the PostgreSQL log write (local, CPU).

Full table and error analysis: [docs/BENCHMARK.md](docs/BENCHMARK.md). Feature importance: `artifacts/shap_importance.png`.

## Pipeline

```
data/raw/*.csv ─► forecast/data.py      complete daily grid, holidays (national/regional/local, transfers),
                                         oil price, store metadata, future rows from test.csv
              ─► forecast/features.py   lags ≥ 14 days, rolling stats on the t−14 series, promo, calendar
              ─► forecast/train.py      Optuna (validation window) ─► 4-fold rolling backtest
                                         ─► best model refit ─► artifacts/ + MLflow + docs/BENCHMARK.md
              ─► forecast/api.py        live inference, replenishment, actuals feedback, monitoring
                                         PostgreSQL: history, backtest, prediction_log, actuals
```

## Design decisions

| Decision | Why |
|---|---|
| Direct 14-day model, every sales lag ≥ 14 | One model predicts the whole window from one origin; no recursive error build-up and no way to read sales the business would not have yet. |
| Oil price lagged 14 days | `oil.csv` contains future prices; using them is leakage. |
| Planned promotions used at t | Promotions are scheduled in advance (they are given in `test.csv`). |
| Target `log1p(sales)` | Sales span 0 to >100k per day across families; log keeps big series from dominating the loss. |
| Tuning window 2017-06-07…06-20, before all test windows | Hyperparameters never see a backtest window. |
| Rolling-origin backtest, 4 × 14 days | Reports variance across origins, not one lucky split. |
| Series with zero sales for 56 days → forecast 0 | Families a store does not carry. |
| Safety stock from per-series backtest residual std | Uncertainty measured on held-out data, not on training fit. |

Leakage is tested, not assumed: `tests/test_core.py` rewrites all sales and oil prices after a cutoff and
asserts every feature row before cutoff + 14 days is unchanged, and that baselines ignore the forecast window.

## Run

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m forecast.data                              # download data (~125 MB) into data/raw/
python -m forecast.train --trials 15                 # tuning + backtest + final model
pytest -q
uvicorn forecast.api:app --port 8000                 # dashboard at http://localhost:8000
mlflow ui --backend-store-uri sqlite:///mlflow.db    # experiment tracking
```

With PostgreSQL (after training):

```bash
docker compose up --build                            # API + Postgres, dashboard at http://localhost:8000
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /forecast?store_nbr=44&family=GROCERY I` | Live 14-day inference; every call is written to `prediction_log` |
| `POST /replenishment` | Order-up-to quantity, safety stock, stockout probability before delivery, days of cover |
| `POST /actuals` | Feed real sales back |
| `GET /monitoring` | Request count, errors, p50/p95 latency, live WAPE vs backtest WAPE, drift alert at 1.25× |
| `GET /series/{store}/{family}` | History, backtest and forecast for the dashboard |

```bash
curl -X POST localhost:8000/replenishment -H "Content-Type: application/json" \
  -d '{"store_nbr":44,"service_level":0.95,"items":[{"family":"GROCERY I","on_hand":3000,"lead_time_days":2,"review_days":7}]}'
```

## Limitations

- The dataset has no inventory, lead times or costs. Stock on hand is an API input; replenishment is a
  standard order-up-to policy, not an optimised one.
- Safety stock uses the empirical quantile of backtest errors summed over the protection window
  (`artifacts/window_z.json`), not σ·√days: daily errors are autocorrelated. Measured on the 4-fold
  backtest, the 95 % multiplier is 1.07× the normal rule for a 1-day window, 1.24× for 3 days,
  1.72× for 9 days (2-day lead + 7-day review) and 2.04× for 14 days. The quantiles are in-sample
  w.r.t. the backtest (per-series σ from the same errors) and cover only 4 folds.
- The live forecast window is 2017-08-16…08-29 (the competition test period). Its actual sales are not
  public, so live accuracy is shown only for actuals posted to `/actuals`.
- Product family is a category, not a SKU. SKU-level demand is sparser and would need intermittent-demand
  methods (Croston/TSB, Tweedie loss).
- Retraining is a manual `python -m forecast.train`; no scheduler, no model registry promotion step.
