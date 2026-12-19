import numpy as np
import pandas as pd
import pytest

from forecast import backtest as bt
from forecast.features import FEATURES, H, make_features
from forecast.replenish import replenishment


def toy_panel(days: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2016-01-01", periods=days, freq="D")
    idx = pd.MultiIndex.from_product([[1, 2], ["A", "B"], dates], names=["store_nbr", "family", "date"])
    df = idx.to_frame(index=False)
    df["sales"] = rng.poisson(20, len(df)).astype("float32")
    df["onpromotion"] = rng.integers(0, 3, len(df)).astype("float32")
    df["oil"] = rng.normal(50, 5, len(df)).astype("float32")
    for c in ["city", "state", "type", "cluster"]:
        df[c] = df["store_nbr"].astype(str)
    for c in ["store_closed", "hol_national", "hol_regional", "hol_local", "event_national", "work_day", "days_to_hol", "days_from_hol"]:
        df[c] = 0
    return df


def test_features_only_see_sales_at_least_H_days_old():
    panel = toy_panel()
    cut = pd.Timestamp("2017-01-01")
    changed = panel.copy()
    changed.loc[changed["date"] >= cut, ["sales", "oil"]] *= 7  # rewrite the "future"
    a, b = make_features(panel)[FEATURES], make_features(changed)[FEATURES]
    safe = panel["date"] < cut + pd.Timedelta(days=H)
    pd.testing.assert_frame_equal(a[safe], b[safe])
    assert not a[~safe].equals(b[~safe]), "perturbation should reach rows >= cut + H"


def test_baselines_ignore_data_from_the_forecast_window():
    panel = toy_panel()
    start = pd.Timestamp("2017-01-01")
    changed = panel.copy()
    changed.loc[changed["date"] >= start, "sales"] = 1e6
    for f in (bt.moving_average, bt.seasonal_naive):
        np.testing.assert_array_equal(f(panel, start), f(changed, start))


def test_split_has_no_overlap():
    feat = make_features(toy_panel())
    start = pd.Timestamp("2017-01-01")
    train, test = bt.split(feat, start)
    assert train["date"].max() < start <= test["date"].min()
    assert test["date"].nunique() == H


def test_metrics():
    m = bt.metrics(np.array([10, 0, 30]), np.array([12, 1, 27]))
    assert m["MAE"] == pytest.approx(2.0)
    assert m["WAPE"] == pytest.approx(6 / 40)
    assert m["bias"] == pytest.approx(0.0)


def test_replenishment():
    flat = [10.0] * 14
    r = replenishment(flat, resid_std=0.0, on_hand=50, lead_time_days=2, review_days=7)
    assert r["order_qty"] == 40 and r["days_of_cover"] == 5 and not r["at_risk"]
    r = replenishment(flat, resid_std=3.0, on_hand=5)
    assert r["at_risk"] and r["stockout_risk_before_delivery"] > 0.99 and r["safety_stock"] > 0
    assert replenishment(flat, resid_std=3.0, on_hand=500)["order_qty"] == 0
    with pytest.raises(ValueError):
        replenishment(flat, 1.0, 10, lead_time_days=10, review_days=7)


def test_empirical_safety_stock():
    from forecast.replenish import window_z_table
    rng = np.random.default_rng(0)
    days = pd.date_range("2017-07-01", periods=14)
    def table(phi):  # AR(1) daily errors, unit marginal variance
        rows = []
        for fold in range(400):
            e = [rng.normal()]
            for _ in range(13):
                e.append(phi * e[-1] + np.sqrt(1 - phi**2) * rng.normal())
            rows.append(pd.DataFrame({"store_nbr": 1, "family": "A", "fold": fold, "date": days, "resid": e, "resid_std": 1.0}))
        return window_z_table(pd.concat(rows), 14)
    flat = [10.0] * 14
    ind, auto = table(0.0), table(0.8)
    base = replenishment(flat, 1.0, 0)["safety_stock"]
    # independent errors: empirical ~ sqrt rule; autocorrelated: strictly larger buffer
    assert replenishment(flat, 1.0, 0, z_table=ind)["safety_stock"] == pytest.approx(base, rel=0.15)
    assert replenishment(flat, 1.0, 0, z_table=auto)["safety_stock"] > 1.3 * base
    r = replenishment(flat, 1.0, 0, z_table=auto)
    assert replenishment(flat, 1.0, 1e6, z_table=auto)["order_qty"] == 0


def test_holiday_distance():
    from forecast.data import HOL_CAP, holiday_distance
    d = pd.Series(pd.to_datetime(["2017-01-01", "2017-01-03", "2017-01-05", "2017-03-01"]))
    to, frm = holiday_distance(d, ["2017-01-03", "2017-01-10"])
    assert list(to) == [2, 0, 5, HOL_CAP] and list(frm) == [HOL_CAP, 0, 2, HOL_CAP]


def test_heldout_coverage():
    from forecast.heldout import heldout_coverage
    rng = np.random.default_rng(1)
    days = pd.date_range("2017-07-01", periods=14)
    rows = []
    for fold in range(4):
        for s in range(300):
            rows.append(pd.DataFrame({"store_nbr": s, "family": "A", "fold": fold, "date": days,
                                      "sales": rng.normal(size=14), "forecast": 0.0}))
    r = heldout_coverage(pd.concat(rows), windows=(1, 14), levels=(0.95,))
    assert set(r["test_fold"]) == {0, 1, 2, 3} and (r["n"] > 0).all()
    # iid normal errors: both rules should land near nominal on held-out data
    assert r["empirical"].mean() == pytest.approx(0.95, abs=0.04)
    assert r["normal"].mean() == pytest.approx(0.95, abs=0.04)


def test_xgboost_model_roundtrip_ubj_and_legacy_json(tmp_path):
    import xgboost as xgb
    X = pd.DataFrame({"a": np.arange(50, dtype=float), "b": np.arange(50)[::-1].astype(float)})
    m = xgb.XGBRegressor(n_estimators=5, enable_categorical=True).fit(X, X["a"] * 2)
    bt.save_model(m, tmp_path)
    assert bt.model_path(tmp_path).name == "model.ubj"
    np.testing.assert_allclose(bt.load_model(tmp_path).predict(X), m.predict(X))
    (tmp_path / "model.ubj").unlink()  # artifacts saved before the switch
    m.save_model(str(tmp_path / "model.json"))
    assert bt.model_path(tmp_path).name == "model.json"
    np.testing.assert_allclose(bt.load_model(tmp_path).predict(X), m.predict(X), rtol=1e-6)
