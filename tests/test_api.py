import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from splatops.api.app import create_app


SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_runs"
BASELINE = "gear_baseline_v1"
SPECULAR = "gear_specular_v2"


def sample(exp_id: str) -> dict:
    return json.loads((SAMPLE_DIR / f"{exp_id}.json").read_text(encoding="utf-8"))


@pytest.fixture
def database_url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'data' / 'runtime' / 'test.db'}"


@pytest.fixture
def client(database_url):
    with TestClient(create_app(database_url)) as client:
        yield client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_save_list_filter_and_get_experiment(client):
    baseline = sample(BASELINE)
    other = sample(SPECULAR)
    other["scene"] = "second_scene"
    for run in (baseline, other):
        response = client.post("/experiments", json=run)
        assert response.status_code == 200
        assert response.json() == {"exp_id": run["exp_id"]}

    assert client.get("/experiments").json() == [baseline, other]
    assert client.get("/experiments", params={"scene": other["scene"]}).json() == [other]
    response = client.get(f"/experiments/{BASELINE}")
    assert response.status_code == 200
    assert response.json() == baseline
    assert client.get("/experiments/missing").status_code == 404


def test_invalid_experiment_returns_422(client):
    invalid = sample(BASELINE)
    invalid["summary"]["psnr"] = "invalid"
    response = client.post("/experiments", json=invalid)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "summary", "psnr"]
    assert client.get("/experiments").json() == []


def test_comparisons_persist_and_filter(database_url):
    with TestClient(create_app(database_url)) as client:
        for exp_id in (BASELINE, SPECULAR):
            assert client.post("/experiments", json=sample(exp_id)).status_code == 200
        same = client.post("/comparisons", json={"baseline_id": BASELINE, "current_id": BASELINE})
        assert same.status_code == 200
        normal = same.json()
        assert normal["has_anomaly"] is False
        assert len(normal["worst_regressions"]) == 3

        response = client.post("/comparisons", json={
            "baseline_id": BASELINE, "current_id": SPECULAR, "top_k": 1,
        })
        assert response.status_code == 200
        anomaly = response.json()
        assert anomaly["has_anomaly"] is True
        assert anomaly["avg_psnr_diff"] == -0.85
        assert [view["view_id"] for view in anomaly["worst_regressions"]] == ["view_04"]

    with TestClient(create_app(database_url)) as reopened:
        assert reopened.get("/comparisons").json() == [anomaly, normal]
        assert reopened.get("/comparisons", params={"only_anomalies": "true"}).json() == [anomaly]


@pytest.mark.parametrize("missing_field", ["baseline_id", "current_id"])
def test_comparison_reports_missing_experiment(client, missing_field):
    assert client.post("/experiments", json=sample(BASELINE)).status_code == 200
    payload = {"baseline_id": BASELINE, "current_id": BASELINE}
    payload[missing_field] = "missing_exp"
    response = client.post("/comparisons", json=payload)
    assert response.status_code == 404
    assert "missing_exp" in response.json()["detail"]
    assert client.get("/comparisons").json() == []
