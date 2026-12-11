import pandas as pd

from forecast.holiday_gap import holiday_gap_by_family, national_holiday_dates


def test_national_holiday_dates_skips_transferred_and_local():
    hol = pd.DataFrame({"date": ["2017-01-01", "2017-01-02", "2017-04-12", "2017-05-01"],
                        "type": ["Holiday", "Transfer", "Holiday", "Holiday"],
                        "locale": ["National", "National", "Local", "National"],
                        "transferred": [True, False, False, False]})
    assert sorted(str(d.date()) for d in national_holiday_dates(hol)) == ["2017-01-02", "2017-05-01"]


def test_gap_by_family_exact():
    d = pd.to_datetime(["2017-08-10", "2017-08-11"])
    pred = pd.DataFrame({"date": list(d) * 2, "family": ["A", "A", "B", "B"],
                         "sales": [10.0, 10.0, 10.0, 10.0], "forecast": [11.0, 15.0, 10.0, 10.0]})
    r = holiday_gap_by_family(pred, d[1:])
    assert r.loc["A", "wape_normal"] == 0.1 and r.loc["A", "wape_hol"] == 0.5 and r.loc["A", "bias_hol"] == 0.5
    assert r.loc["A", "ratio"] == 5.0 and r.loc["B", "wape_hol"] == 0.0
