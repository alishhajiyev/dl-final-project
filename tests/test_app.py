"""API tests. They need the prepared data (python -m src.data.prepare) and are skipped without it."""
import pytest

from src.config import DATA_PROC, ROOT

pytestmark = pytest.mark.skipif(not (DATA_PROC / "ind30.parquet").exists(), reason="data not prepared")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.app.main import api
    return TestClient(api)


def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and len(h["assets"]) == 30


def test_recommend_latest_and_dated(client):
    for body in ({}, {"date": "2015-06-30"}, {"date": "2015-06-30", "holdings": {"Food": 0.5, "Oil": 0.2}}):
        r = client.post("/recommend", json=body)
        assert r.status_code == 200, r.text
        out = r.json()
        w = out["weights"]
        assert len(w) == 31 and abs(sum(w.values()) - 1) < 1e-3 and min(w.values()) >= 0
        assert abs(sum(out["trades"].values())) < 1e-3
    assert out["current"]["Food"] == 0.5 and out["current"]["CASH"] == pytest.approx(0.3)
    assert out["as_of"] == "2015-06-30" and out["data_split"] == "test"


def test_recommend_does_not_see_the_future(client):
    """The same date must give the same answer whatever happened afterwards (compare with truncated data)."""
    from src.app.main import advisor
    full = advisor.recommend("2012-03-30")
    m = advisor.market
    t = m.index_of("2012-03-30", "right")
    csv = "date," + ",".join(m.assets) + ",RF\n" + "\n".join(
        f"{m.dates[i]}," + ",".join(repr(float(x)) for x in m.R[i]) + f",{float(m.rf[i])!r}" for i in range(t - 400, t))
    cut = advisor.recommend_csv(csv)
    assert cut["as_of"] == full["as_of"]
    assert max(abs(cut["weights"][k] - full["weights"][k]) for k in full["weights"]) < 2e-3


def test_bad_requests(client):
    assert client.post("/recommend", json={"holdings": {"Nope": 0.1}}).status_code == 422
    assert client.post("/recommend", json={"holdings": {"Food": 1.5}}).status_code == 422
    assert client.post("/recommend_csv", json={"csv": "date,A,B\n2020-01-01,0.1,0.2\n"}).status_code == 422
    assert client.post("/backtest", json={"start": "2020-01-01", "end": "2020-01-15"}).status_code == 422


def test_csv_with_other_universe(client):
    out = client.post("/recommend_csv", json={"csv": (ROOT / "docs" / "demo_returns.csv").read_text()}).json()
    assert set(out["weights"]) == {"Banks", "Energy", "Telecom", "Retail", "Tech", "Gold", "CASH"}
    assert abs(sum(out["weights"].values()) - 1) < 1e-3


def test_backtest(client):
    out = client.post("/backtest", json={"start": "2019-01-01", "end": "2020-12-31", "cost_bps": 10}).json()
    assert "Equal weight (1/N)" in out["strategies"] and len(out["dates"]) > 400
    for s in out["strategies"].values():
        assert len(s["wealth"]) == len(out["dates"]) and -1 < s["metrics"]["max_drawdown"] <= 0
