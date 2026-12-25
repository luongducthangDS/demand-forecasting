import numpy as np
import pandas as pd

from forecast.heldout import band_coverage


def test_band_coverage_exact_two_point_errors():
    # every series: resid alternates -1/+1 -> std ~1; with z>=1 band must contain all actuals (forecast 10, sales 9/11)
    days = pd.date_range("2017-07-01", periods=14)
    rows = [{"store_nbr": s, "family": "A", "fold": f, "date": d, "forecast": 10.0, "sales": 10.0 + (-1) ** i}
            for s in range(3) for f in range(2) for i, d in enumerate(days)]
    r = band_coverage(pd.DataFrame(rows), band=0.80)
    assert set(r["z"]) == {"empirical", "normal"} and (r["n"] == 42).all()
    assert np.allclose(r.loc[r["z"] == "empirical", "coverage"], 1.0)

