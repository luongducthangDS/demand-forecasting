# Tasks

## Done (2026-11-09)
- [x] Data pipeline, leakage-safe features, baselines
- [x] Optuna + rolling backtest + refit, SHAP, MLflow
- [x] FastAPI, PostgreSQL logging, replenishment, monitoring, dashboard, Docker compose
- [x] Public repo

## Next (top to bottom)
- [x] Safety stock from the empirical quantile of backtest errors summed over the protection window (code + synthetic test done 2026-12-11; needs `python -m forecast.train` to produce `artifacts/window_z.json`, until then API falls back to σ·√days)
- [x] Retrained 2026-12-11; `window_z.json` ratio vs σ·√days measured (1.07× at 1 day … 2.04× at 14 days, p95); README caveat updated
- [x] Holiday features `days_to_hol`/`days_from_hol` (national, capped 30), retrained 2026-12-11: holiday WAPE 0.182 → 0.179, overall XGBoost 0.1129 → 0.1129 (no gain). Holiday × family not added: trees already split on family × hol_national; gap is not closed (see PROGRESS)
- [x] CI workflow `.github/workflows/ci.yml` (2026-12-11): runs `pytest --ignore=tests/test_api.py`; test_core uses synthetic data, no download needed. Not yet run on GitHub (no push); test_api excluded because model files are gitignored

## Approved 2026-12-11 (user approved the night-run proposals, top to bottom)
- [x] Held-out check for window quantiles (2026-12-12, `forecast/heldout.py` + test): empirical 0.925-0.932 vs sqrt rule 0.75-0.82 at nominal 0.95 for 7-14 day windows; see PROGRESS
- [x] Tests for `replenish.py` (2026-12-12, `tests/test_replenish.py`): `window_z_table` exact on constant errors, zero-std rows dropped, σ·√days fallback closed form, z_table vs normal agreement, validation. Found and fixed a bug (see PROGRESS)
- [x] National-holiday error gap broken down by family (2026-12-12, `forecast/holiday_gap.py` + test): the backtest contains exactly ONE national-holiday date (2017-08-11, a Friday bridge day), so the 61 % gap is one day in one fold, over-forecast +8.4 %. Local/regional flags already exist as features (`hol_local`, `hol_regional`); not retrained. See PROGRESS
- [~] **S0 (làm một phần 2026-12-19, xem PROGRESS: đã đo RAM trong docker 19/12: 328 MiB < 512 MiB; còn bake artifacts vào image, deploy)** Hoàn thiện sản phẩm dùng thử (user yêu cầu 19/12, ưu tiên trên mọi việc khác)** Dashboard `forecast/dashboard.html` đã có: kiểm đủ luồng chọn cửa hàng/sản phẩm → dự báo + khoảng quantile → đề xuất nhập hàng, chạy không cần Postgres (artifact có sẵn), sửa chỗ hỏng. Yêu cầu chung: FastAPI + HTML/JS thuần (không Streamlit cho demo public), giao diện tiếng Việt, dùng được ở 390 px, chạy được không cần khoá API trả tiền (thiếu khoá thì chế độ demo dùng model/dữ liệu mở hoặc kết quả đã chạy, ghi rõ trên giao diện), có dữ liệu mẫu bấm là chạy, không lưu dữ liệu người dùng. Test API bằng TestClient; mở bằng Playwright, xem console, chụp ảnh vào `docs/img/`. Đích deploy: Render free (512 MB RAM, 0,1 CPU, ngủ sau 15 phút, khởi động lại ~1 phút): app phải chạy dưới 512 MB, đo RAM bằng `docker run --memory=512m` rồi ghi số vào README. Dockerfile đọc biến `$PORT` để cùng image chạy được trên Render, Cloud Run, Koyeb, Railway; có `/healthz`. README: mục "Dùng thử" đặt link demo cloud ở đầu (để `TODO: link` tới khi deploy) và ảnh chụp; không hướng dẫn người dùng cuối chạy local. Khoá API (nếu có) chỉ đọc từ biến môi trường của nền tảng. Deploy thật, tạo tài khoản, push là việc user (hoặc phiên ban ngày được user cho phép) làm, không phải bộ chạy đêm.
- [ ] Evaluate holiday handling on a backtest that includes several national holidays (needs a window outside the current 4 folds; changing backtest windows is forbidden by RULES.md, so decide with the user first)

## Tự đề xuất 2026-12-25
- [x] Đo độ phủ held-out của dải 80 % trên dashboard (`forecast/heldout.py::band_coverage` + `tests/test_heldout.py`): leave-one-fold-out, σ và z từ 3 fold, đo trên fold thứ 4. Trung bình 4 fold: empirical 0.8215, normal 0.8153 (danh nghĩa 0.80); fold 1 cao nhất 0.852. Dải đạt yêu cầu, không đổi code API.
