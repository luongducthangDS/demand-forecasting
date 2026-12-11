from math import sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from forecast.replenish import LEVELS, replenishment, window_z_table

FLAT = [10.0] * 14
Z95 = NormalDist().inv_cdf(0.95)


def err_frame(resid_by_series: dict, std: float = 2.0) -> pd.DataFrame:
    days = pd.date_range("2017-07-01", periods=14)
    return pd.concat([
        pd.DataFrame({"store_nbr": s, "family": "A", "fold": 0, "date": days, "resid": r, "resid_std": std})
        for s, r in resid_by_series.items()])


def test_window_z_table_exact_on_constant_errors():
    # resid = 2 every day, std = 2 -> window sum n*2, standardised = n*2/(2*sqrt(n)) = sqrt(n) at all quantiles
    t = window_z_table(err_frame({1: [2.0] * 14, 2: [2.0] * 14}), 14)
    assert sorted(t) == list(range(1, 15))
    assert all(len(v) == len(LEVELS) for v in t.values())
    for n in (1, 4, 9, 14):
        assert t[n] == pytest.approx([sqrt(n)] * len(LEVELS))


def test_window_z_table_drops_zero_std_series():
    bad = err_frame({1: [100.0] * 14}, std=0.0)
    good = err_frame({2: [2.0] * 14})
    assert window_z_table(pd.concat([bad, good]), 14) == window_z_table(good, 14)


def test_fallback_matches_sqrt_rule_closed_form():
    # no z_table: safety stock = z * sigma * sqrt(lead + review)
    r = replenishment(FLAT, resid_std=3.0, on_hand=0, lead_time_days=2, review_days=7)
    assert r["demand_protection_window"] == 90.0
    assert r["safety_stock"] == pytest.approx(Z95 * 3.0 * sqrt(9), abs=0.01)
    assert r["order_up_to"] == pytest.approx(90 + Z95 * 9, abs=0.01)
    assert r["order_qty"] == r["order_up_to"]  # nothing on hand or on order
    # stock exactly at expected lead-time demand -> 50 % stockout risk
    r = replenishment(FLAT, resid_std=3.0, on_hand=20, lead_time_days=2)
    assert r["stockout_risk_before_delivery"] == pytest.approx(0.5)
    assert r["at_risk"]


def test_fallback_and_z_table_agree_when_table_is_normal():
    nd = NormalDist()
    normal = {n: [nd.inv_cdf(min(max(p, 0.001), 0.999)) for p in LEVELS] for n in range(1, 15)}
    a = replenishment(FLAT, 3.0, 15)
    b = replenishment(FLAT, 3.0, 15, z_table=normal)
    assert b["safety_stock"] == pytest.approx(a["safety_stock"], rel=0.01)
    assert b["stockout_risk_before_delivery"] == pytest.approx(a["stockout_risk_before_delivery"], abs=0.01)


def test_wider_z_table_raises_buffer_and_risk():
    wide = {n: [2 * x for x in [NormalDist().inv_cdf(min(max(p, 0.001), 0.999)) for p in LEVELS]] for n in range(1, 15)}
    base = replenishment(FLAT, 3.0, 22)
    w = replenishment(FLAT, 3.0, 22, z_table=wide)
    assert w["safety_stock"] == pytest.approx(2 * base["safety_stock"], rel=0.02)
    assert w["stockout_risk_before_delivery"] > base["stockout_risk_before_delivery"]  # position above mean: heavier tail -> more risk


def test_validation_and_zero_sigma():
    with pytest.raises(ValueError):
        replenishment(FLAT, 1.0, 0, service_level=1.0)
    with pytest.raises(ValueError):
        replenishment(FLAT, 1.0, 0, service_level=0.4)
    with pytest.raises(ValueError):
        replenishment(FLAT, 1.0, 0, lead_time_days=0)
    r = replenishment(FLAT, 0.0, 15, lead_time_days=2)  # sigma 0: deterministic, 20 demand > 15 stock
    assert r["safety_stock"] == 0 and r["stockout_risk_before_delivery"] == 1.0
    assert replenishment(FLAT, 0.0, 25)["stockout_risk_before_delivery"] == 0.0
