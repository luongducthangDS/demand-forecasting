# Design

## Dashboard (`forecast/dashboard.html`)
- Tokens in `:root`: `--bg #f7f7f5`, `--card #fff`, `--ink #1d1d1b`, `--muted #6b6b66`, `--line #e3e3de`; status `--bad #c0392b`, `--ok #2e7d4f`.
- Series colors: actual `#1d1d1b` (1.5px), backtest `#2a6fdb` (2px), MA28 `#b0b0aa` dashed 4/3, forecast `#e07a1f` (2.5px).
- Font: `14px/1.45 system-ui, sans-serif`; h1 20px; labels 12px muted.
- Components: `.card` (white, 1px line border, radius 10px, padding 14px), `.tile` KPI (20px bold value + 12px muted caption), dark filled buttons, inputs with radius 6px.
- Chart.js 4.4.1 from cdnjs; one line chart per store × family. UI labels in Vietnamese (Thực tế, Backtest, MA28, Dự báo).
- No dark mode. (unverified: not checked whether this is intentional)

## API output
JSON. Forecast rows are `{date, sales}`; replenishment returns per-item order-up-to quantity, safety stock, stockout probability and days of cover. `/monitoring` returns counts, p50/p95 latency, live vs backtest WAPE and a drift flag.

## Reports
`docs/BENCHMARK.md`: Markdown tables per model (MAE, RMSE, WAPE, WAPE std across folds, bias) plus error breakdowns (holiday vs normal, by family).
