"""Exercise HTTP entry points, persistent state, and atomic model activation."""
import json
import math
import time

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from urbanpulse import api, service


@pytest.fixture
def client(tmp_path, monkeypatch):
    db = create_engine(f"sqlite:///{tmp_path / 'test.sqlite'}")
    sessions = sessionmaker(db, expire_on_commit=False)
    for module in (api, service):
        monkeypatch.setattr(module, "Session", sessions)
    monkeypatch.setattr(service, "engine", db)
    monkeypatch.setattr(service, "STATE", tmp_path)
    service.replay.cache_clear()
    service.snapshot.cache_clear()
    with TestClient(api.app) as c:
        yield c
    db.dispose()


def test_benchmark_inference_and_explanations(client):
    ds = client.get("/api/datasets").json()["datasets"]
    fd = next(row for row in ds if row["id"] == "fd001")
    assert fd["trained"] and fd["units"] == 100
    fleet = client.get("/equipment").json()
    assert len(fleet["equipment"]) == 100 and 0 <= fleet["decision_threshold"] <= 1
    row = max(fleet["equipment"], key=lambda u: u["failure_probability"])
    body = {"unit_id": row["id"]}
    result = client.post("/api/predict/failure", json=body).json()
    assert result["failure_probability"] == pytest.approx(row["failure_probability"])
    assert client.get(f"/equipment/{row['id']}/health").json()["health"] == row["health"]
    limited = client.get(f"/equipment/{row['id']}/sensors?limit=3&end_cycle=10&sensor=sensor_11").json()
    assert len(limited["readings"]) == len(limited["forecast_history"]) == 3
    assert limited["readings"][-1]["cycle"] == 10
    future = client.post("/predict/forecast", json={**body, "end_cycle": 10}).json()["forecast"]
    assert all(p["cycle"] > 10 and p["lower"] <= p["value"] <= p["upper"] for p in future)
    rul = client.post("/predict/rul", json=body).json()
    assert rul["rul_interval"][0] <= rul["rul"] <= rul["rul_interval"][1]
    history = client.get(f"/equipment/{row['id']}/degradation").json()["history"]
    assert history[-1]["rul"] == pytest.approx(rul["rul"], abs=1e-3)
    explanation = client.post("/explain/prediction", json=body).json()
    assert explanation["global"] and explanation["local"] and explanation["summary"]
    assert sum(x["contribution"] for x in explanation["local"]) + explanation["base_value"] == pytest.approx(explanation["output_value"])
    report = client.get(f"/report/{row['id']}")
    assert "attachment" in report.headers["content-disposition"] and report.json()["unit_id"] == row["id"]


def test_collective_experiment_and_alert_history(client):
    b = {"dataset_id": "demo", "unit_id": "DEMO-001"}
    result = client.post("/api/detect/collective-anomalies", json=b).json()
    assert len(result["heatmap"]["sensors"]) == len(result["heatmap"]["current"])
    assert result["comparison"]["methods"]["Collective"]["detected_events"] == 3
    assert result["comparison"]["methods"]["Z-score"]["detected_events"] == 0
    assert client.post("/predict/failure", json=b).json()["failure_probability"] is None
    assert client.post("/explain/prediction", json=b).status_code == 409
    alert = client.get("/alerts?dataset_id=demo").json()["alerts"][0]
    assert client.patch(f"/alerts/{alert['id']}?dataset_id=demo", json={"acknowledged": True}).json()["acknowledged"]
    assert client.patch(f"/alerts/{alert['id']}?dataset_id=fd001", json={"acknowledged": False}).status_code == 404
    service.snapshot.cache_clear()
    history = client.get("/alerts?dataset_id=demo").json()["alerts"]
    assert next(a for a in history if a["id"] == alert["id"])["acknowledged"]


def test_upload_train_and_predict(client):
    data = [{"unit_id": f"P-{u}", "cycle": i, "pressure": math.sin(i / 5) + u,
             "temp": 20 + math.cos(i / 8) + .02 * i} for u in range(8) for i in range(1, 53)]
    content = json.dumps(data).encode()
    def upload():
        return client.post("/datasets/upload", files={"file": ("pumps.json", content, "application/json")}).json()
    row = upload()
    assert upload()["id"] == row["id"] and row["trained"] is False
    query = {"dataset_id": row["id"], "unit_id": "P-3"}
    assert client.post("/predict/forecast", json=query).status_code == 409
    queued = client.post("/models/train", json={"dataset_id": row["id"]})
    assert queued.status_code == 202
    assert client.post("/models/train", json={"dataset_id": row["id"]}).status_code == 409
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        job = client.get(f"/jobs/{queued.json()['id']}").json()
        if job["status"] in ("failed", "succeeded"):
            break
        time.sleep(.1)
    assert job["status"] == "succeeded", job
    forecast = client.post("/predict/forecast", json=query).json()
    assert forecast["forecast"] and forecast["artifact_version"] == job["id"]
    assert client.post("/predict/rul", json=query).json()["rul"] is None


def test_validation_and_failed_job(client):
    assert client.post("/datasets/upload", files={"file": ("broken.csv", b"hello", "text/csv")}).status_code == 422
    assert client.get("/equipment?dataset_id=unknown").status_code == 404
    assert client.post("/predict/forecast", json={"unit_id": "FD-001", "overrides": {"absent": 1}}).status_code == 422
    row = client.post("/datasets/upload", files={"file": ("short.csv", b"cycle,unit_id,a,b\n1,one,2,4\n")}).json()
    job = service.start_job(service.dataset(row["id"]), 20)
    service.train(job.id)
    assert client.get(f"/jobs/{job.id}").json()["status"] == "failed"
    assert service.dataset(row["id"]).version is None


def test_failed_retraining_preserves_active_version(client, monkeypatch):
    from urbanpulse import models
    original = service.dataset("demo").version
    def failed_fit(*args, **kwargs):
        raise ValueError("Insufficient usable calibration observations.")
    monkeypatch.setattr(models, "fit_models", failed_fit)
    job = service.start_job(service.dataset("demo"), 10)
    service.train(job.id)
    assert client.get(f"/jobs/{job.id}").json()["status"] == "failed"
    assert service.dataset("demo").version == original
    result = client.post("/predict/forecast", json={"dataset_id": "demo", "unit_id": "DEMO-001"})
    assert result.status_code == 200 and result.json()["forecast"]
