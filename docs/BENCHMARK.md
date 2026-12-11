# Benchmark: rolling-origin backtest

4 folds × 14-day horizon, origins 2017-06-21, 2017-07-05, 2017-07-19, 2017-08-02; 1782 series (store × family). Metrics pooled over all folds (unit: sales units/day).

| Model | MAE | RMSE | WAPE | WAPE std across folds | RMSLE | Bias |
|---|---|---|---|---|---|---|
| XGBoost **(selected)** | 53.4 | 206.8 | 0.1129 | 0.0103 | 0.3902 | -0.0238 |
| LightGBM_tuned | 54.1 | 208.3 | 0.1143 | 0.0120 | 0.3885 | -0.0160 |
| LightGBM_default | 54.2 | 207.9 | 0.1146 | 0.0103 | 0.3903 | -0.0226 |
| SeasonalNaive | 89.7 | 339.4 | 0.1895 | 0.0292 | 0.5454 | +0.0320 |
| MovingAverage28 | 109.4 | 379.7 | 0.2310 | 0.0195 | 0.4767 | +0.0176 |

XGBoost lowers WAPE by 51.1% vs MovingAverage28.

## Error analysis (selected model)

WAPE by horizon day (1 = day after origin):

| 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.097 | 0.118 | 0.111 | 0.096 | 0.106 | 0.112 | 0.111 | 0.105 | 0.131 | 0.139 | 0.122 | 0.110 | 0.112 | 0.119 |

WAPE per fold: 0: 0.105, 1: 0.101, 2: 0.126, 3: 0.120

WAPE on normal days: 0.112; on national holidays: 0.179

Top 10 families by share of total absolute error:

| Family | WAPE | Share of error |
|---|---|---|
| BEVERAGES | 0.127 | 25.5% |
| GROCERY I | 0.088 | 22.7% |
| CLEANING | 0.182 | 13.4% |
| PRODUCE | 0.072 | 9.6% |
| DAIRY | 0.082 | 4.1% |
| BREAD/BAKERY | 0.099 | 3.1% |
| MEATS | 0.122 | 2.6% |
| HOME CARE | 0.145 | 2.6% |
| PERSONAL CARE | 0.137 | 2.4% |
| POULTRY | 0.104 | 2.3% |

Tuned params (267 rounds): `{"bagging_fraction": 0.9023100427449648, "bagging_freq": 1, "feature_fraction": 0.4510513749033046, "lambda_l2": 0.5476347438288777, "learning_rate": 0.05, "min_data_in_leaf": 123, "num_leaves": 264, "objective": "huber"}`
