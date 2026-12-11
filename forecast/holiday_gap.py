"""Where does the national-holiday error gap come from? Breakdown of backtest error by family.

    python -m forecast.holiday_gap   # reads artifacts/backtest_predictions.parquet + data/raw/holidays_events.csv
"""
import numpy as np
import pandas as pd


def national_holiday_dates(hol: pd.DataFrame) -> np.ndarray:
    """Same definition as data._holiday_flags: transferred holidays are normal days."""
    h = hol[~hol["transferred"]]
    return pd.to_datetime(h[(h["locale"] == "National") & h["type"].isin(["Holiday", "Transfer", "Additional", "Bridge"])]["date"]).unique()


def _wape(d: pd.DataFrame) -> float:
    s = d["sales"].sum()
    return float((d["sales"] - d["forecast"]).abs().sum() / s) if s > 0 else float("nan")


def holiday_gap_by_family(pred: pd.DataFrame, hol_dates) -> pd.DataFrame:
    """Per family: WAPE on normal vs holiday days, ratio, relative bias on holiday days, holiday sales."""
    is_h = pred["date"].isin(hol_dates)
    rows = []
    for fam, g in pred.groupby("family", observed=True):
        h, n = g[is_h[g.index]], g[~is_h[g.index]]
        hs = h["sales"].sum()
        rows.append({"family": fam, "wape_normal": _wape(n), "wape_hol": _wape(h),
                     "bias_hol": float((h["forecast"].sum() - hs) / hs) if hs > 0 else float("nan"), "sales_hol": float(hs)})
    out = pd.DataFrame(rows).set_index("family")
    out["ratio"] = out["wape_hol"] / out["wape_normal"]
    return out.sort_values("sales_hol", ascending=False)


if __name__ == "__main__":
    p = pd.read_parquet("artifacts/backtest_predictions.parquet")
    d = national_holiday_dates(pd.read_csv("data/raw/holidays_events.csv"))
    print("holiday dates inside backtest windows:", [str(x.date()) for x in p["date"].drop_duplicates() if x in set(d)])
    print(holiday_gap_by_family(p, d).head(12).round(3).to_string())
