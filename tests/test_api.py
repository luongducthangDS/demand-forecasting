"""Runs against real artifacts (python -m forecast.train first); uses a throwaway SQLite DB."""
import os
from pathlib import Path

import pytest

ART = Path(os.getenv("ARTIFACTS_DIR", Path(__file__).resolve().parent.parent / "artifacts"))
# report.json is committed but model.* is not, so only the model file proves that training has run.
pytestmark = pytest.mark.skipif(not any(ART.glob("model.*")), reason="run forecast.train first")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["DATABASE_URL"] = f"sqlite:///{(tmp_path_factory.mktemp('db') / 't.db').as_posix()}"
    from fastapi.testclient import TestClient

    from forecast.api import app
    with TestClient(app) as c:
        yield c


def test_forecast_replenish_monitoring_flow(client):
    assert client.get("/health").json()["status"] == "ok"
    fc = client.get("/forecast", params={"store_nbr": 44, "family": "GROCERY I"}).json()["forecast"]
    assert len(fc) == 14 and all(d["sales"] >= 0 for d in fc)

    r = client.post("/replenishment", json={"store_nbr": 44, "items": [{"family": "GROCERY I", "on_hand": 0}]})
    item = r.json()["items"][0]
    assert item["at_risk"] and item["order_qty"] > 0

    assert client.get("/forecast", params={"store_nbr": 44, "family": "NOPE"}).status_code == 404
    assert client.post("/replenishment", json={"store_nbr": 44, "items": [
        {"family": "GROCERY I", "on_hand": 1, "lead_time_days": 10, "review_days": 10}]}).status_code == 422

    actual = [{"date": d["date"], "store_nbr": 44, "family": "GROCERY I", "sales": d["sales"] * 1.1} for d in fc]
    assert client.post("/actuals", json=actual).json()["inserted"] == 14
    live = client.get("/monitoring").json()["live"]
    assert live["n"] == 14 and live["WAPE"] == pytest.approx(1 / 11, rel=1e-3)

    detail = client.get("/series/44/GROCERY I").json()
    assert detail["history"] and detail["backtest"] and len(detail["forecast"]) == 14


def test_band_healthz_and_demo_mode(client, monkeypatch):
    assert client.get("/healthz").json() == {"ok": True}
    d = client.get("/series/44/GROCERY I").json()
    assert 0 < d["band"] < 1
    assert all(0 <= r["lo"] <= r["sales"] <= r["hi"] for r in d["forecast"])
    assert any(r["hi"] > r["sales"] for r in d["forecast"])

    import forecast.api as api
    monkeypatch.setattr(api, "DEMO", True)
    n0 = api.engine.connect().exec_driver_sql("SELECT count(*) FROM prediction_log").scalar()
    client.post("/replenishment", json={"store_nbr": 44, "items": [{"family": "GROCERY I", "on_hand": 5}]})
    assert api.engine.connect().exec_driver_sql("SELECT count(*) FROM prediction_log").scalar() == n0
    assert client.post("/actuals", json=[{"date": "2017-08-16", "store_nbr": 44, "family": "GROCERY I", "sales": 1}]).status_code == 403
    assert client.get("/health").json()["demo"] is True
