"""Held-out coverage of window safety stock: fit on 3 backtest folds, measure on the 4th (all 4 rotations).

    python -m forecast.heldout   # reads artifacts/backtest_predictions.parquet
"""
from math import sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

from forecast.replenish import LEVELS, window_z_table

KEYS = ["store_nbr", "family"]


def _with_std(pred: pd.DataFrame, std_from: pd.DataFrame) -> pd.DataFrame:
    s = std_from.groupby(KEYS, observed=True)["resid"].std().rename("resid_std").reset_index()
    return pred.merge(s, on=KEYS)


def heldout_coverage(pred: pd.DataFrame, windows=(1, 7, 9, 14), levels=(0.90, 0.95)) -> pd.DataFrame:
    """pred: store_nbr, family, fold, date, sales, forecast. Std and z-table come from the training folds only.
    Coverage = share of held-out (series, fold) whose first-n-day error sum is <= z * std * sqrt(n)."""
    pred = pred.assign(resid=pred["sales"] - pred["forecast"])
    nd, rows = NormalDist(), []
    for k in sorted(pred["fold"].unique()):
        tr, te = pred[pred["fold"] != k], pred[pred["fold"] == k]
        tr = _with_std(tr, tr)
        zt = window_z_table(tr, max(windows))
        te = _with_std(te, tr)  # std from training folds; series without one are dropped
        te = te[te["resid_std"] > 0].sort_values("date")
        te = te.assign(day=te.groupby(KEYS, observed=True).cumcount() + 1)
        csum = te.groupby(KEYS, observed=True)["resid"].cumsum()
        for n in windows:
            m = te["day"] == n
            x = csum[m] / (te.loc[m, "resid_std"] * sqrt(n))
            for p in levels:
                rows.append({"test_fold": k, "days": n, "level": p, "n": int(m.sum()),
                             "normal": float((x <= nd.inv_cdf(p)).mean()),
                             "empirical": float((x <= np.interp(p, LEVELS, zt[n])).mean())})
    return pd.DataFrame(rows)


def band_coverage(pred: pd.DataFrame, band: float = 0.80) -> pd.DataFrame:
    """Held-out share of daily actuals inside the dashboard band forecast ± z·σ, clipped at 0 (as api.py draws it).
    σ and z (empirical 1-day quantile at (1+band)/2) come from the 3 training folds. Also returns the normal-z band."""
    pred = pred.assign(resid=pred["sales"] - pred["forecast"])
    p, rows = (1 + band) / 2, []
    for k in sorted(pred["fold"].unique()):
        tr, te = pred[pred["fold"] != k], pred[pred["fold"] == k]
        tr = _with_std(tr, tr)
        z_emp = float(np.interp(p, LEVELS, window_z_table(tr, 1)[1]))
        te = _with_std(te, tr)
        te = te[te["resid_std"] > 0]
        for name, z in (("empirical", z_emp), ("normal", NormalDist().inv_cdf(p))):
            lo = (te["forecast"] - z * te["resid_std"]).clip(lower=0)
            hi = te["forecast"] + z * te["resid_std"]
            rows.append({"test_fold": k, "z": name, "z_value": z, "n": len(te),
                         "coverage": float(((te["sales"] >= lo) & (te["sales"] <= hi)).mean())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from forecast.train import ART
    r = heldout_coverage(pd.read_parquet(ART / "backtest_predictions.parquet"))
    print(r.groupby(["days", "level"])[["normal", "empirical"]].mean().round(4).to_string())
    print(r.round(4).to_string(index=False))
    b = band_coverage(pd.read_parquet(ART / "backtest_predictions.parquet"))
    print("\n80% daily band coverage (held-out):")
    print(b.groupby("z")["coverage"].mean().round(4).to_string())
    print(b.round(4).to_string(index=False))
