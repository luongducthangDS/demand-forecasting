"""Order-up-to replenishment from a daily forecast and the backtest error spread.

The dataset has no inventory, so stock on hand is an input (from the ERP/WMS in a real deployment).
"""
from math import sqrt
from statistics import NormalDist

import numpy as np

LEVELS = np.round(np.arange(0.50, 0.9951, 0.005), 3)  # service levels the empirical table covers


def window_z_table(err: "pd.DataFrame", horizon: int = 14) -> dict[int, list[float]]:
    """Empirical standardised quantiles of window-summed backtest errors.

    err: columns store_nbr, family, fold, date, resid (= actual - forecast), resid_std (per series).
    For n = 1..horizon: sum resid over the first n days of every (series, fold), divide by
    resid_std*sqrt(n), take quantiles at LEVELS. The ratio to the sqrt-rule is 1 when daily errors are
    independent and normal, and grows when they are autocorrelated or heavy-tailed.
    """
    e = err[err["resid_std"] > 0].sort_values("date")
    e = e.assign(day=e.groupby(["store_nbr", "family", "fold"], observed=True).cumcount() + 1)
    csum = e.groupby(["store_nbr", "family", "fold"], observed=True)["resid"].cumsum()
    out = {}
    for n in range(1, horizon + 1):
        m = e["day"] == n
        out[n] = np.quantile(csum[m] / (e.loc[m, "resid_std"] * sqrt(n)), LEVELS).tolist()
    return out


def replenishment(forecast: list[float], resid_std: float, on_hand: float, on_order: float = 0.0,
                  lead_time_days: int = 2, review_days: int = 7, service_level: float = 0.95,
                  z_table: dict | None = None) -> dict:
    protect = lead_time_days + review_days
    if lead_time_days < 1 or review_days < 0 or protect > len(forecast):
        raise ValueError(f"lead_time_days >= 1 and lead_time + review <= {len(forecast)} required")
    if not 0.5 <= service_level < 1:
        raise ValueError("service_level must be in [0.5, 1)")
    nd = NormalDist()
    position = on_hand + on_order

    # z_table (from window_z_table) replaces the normal quantile/cdf by the empirical one of the
    # standardised window error; without it, sqrt(days) assumes independent normal daily errors.
    def zq(n: int, p: float) -> float:
        return float(np.interp(p, LEVELS, z_table[n])) if z_table else nd.inv_cdf(p)

    def cdf(n: int, x: float) -> float:  # x standardised; empirical table only covers LEVELS >= 0.5
        if z_table and x >= z_table[n][0]:
            return float(np.interp(x, z_table[n], LEVELS))  # clamps to 0.995 above the table
        # below the empirical median (or no table) the table has no data: clamping would cap
        # stockout risk at 0.5 for any position under expected demand, so use the normal cdf there
        return nd.cdf(x)

    z = zq(protect, service_level)
    mu_p, sd_p = sum(forecast[:protect]), resid_std * sqrt(protect)
    order_up_to = mu_p + z * sd_p

    mu_lt, sd_lt = sum(forecast[:lead_time_days]), resid_std * sqrt(lead_time_days)
    if sd_lt > 0:
        risk = 1 - cdf(lead_time_days, (position - mu_lt) / sd_lt)
    else:
        risk = float(mu_lt > position)

    cum, cover = 0.0, len(forecast)
    for day, f in enumerate(forecast):
        cum += f
        if cum > on_hand:
            cover = day
            break

    return {
        "demand_protection_window": round(mu_p, 2),
        "safety_stock": round(z * sd_p, 2),
        "order_up_to": round(order_up_to, 2),
        "order_qty": round(max(0.0, order_up_to - position), 2),
        "stockout_risk_before_delivery": round(risk, 4),
        "at_risk": risk > 1 - service_level,
        "days_of_cover": cover,
    }
