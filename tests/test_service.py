import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from drift_serving_lab.data import FEATURES, TARGET
from drift_serving_lab.drift import ErrorMonitor, FeatureMonitor
from drift_serving_lab.model import ModelStore, train
from drift_serving_lab.service import Pipeline, create_app


def build(tmp_path):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({name: rng.normal(size=200) for name in FEATURES})
    frame["hour"] = rng.integers(0, 24, size=200)
    frame["month"] = rng.integers(1, 13, size=200)
    frame[TARGET] = rng.normal(size=200)
    features = FEATURES + ["hour", "month"]
    model = train(frame.iloc[:150], frame.iloc[150:], features, TARGET)
    pipeline = Pipeline(
        store=ModelStore(current=model),
        monitor=FeatureMonitor(reference={name: frame[name].to_numpy() for name in features}, window=20),
        errors=ErrorMonitor(baseline_mae=model.validation_mae, window=5),
        log_path=tmp_path / "predictions.sqlite",
    )
    return pipeline, frame, features


def test_predict_returns_a_float(tmp_path):
    pipeline, frame, features = build(tmp_path)
    client = TestClient(create_app(pipeline))
    response = client.post("/predict", json={"features": {name: float(frame[name].iloc[0]) for name in features}})
    assert response.status_code == 200 and isinstance(response.json()["prediction"], float)


def test_predict_rejects_missing_features(tmp_path):
    pipeline, _, _ = build(tmp_path)
    client = TestClient(create_app(pipeline))
    assert client.post("/predict", json={"features": {"T": 1.0}}).status_code == 422


def test_health_reports_the_model(tmp_path):
    pipeline, _, _ = build(tmp_path)
    body = TestClient(create_app(pipeline)).get("/health").json()
    assert body["status"] == "ok" and body["model_version"] == 1


def test_predictions_are_logged(tmp_path):
    import sqlite3

    pipeline, frame, features = build(tmp_path)
    client = TestClient(create_app(pipeline))
    client.post("/predict", json={"features": {name: float(frame[name].iloc[0]) for name in features}})
    with sqlite3.connect(tmp_path / "predictions.sqlite") as connection:
        assert connection.execute("SELECT count(*) FROM predictions").fetchone()[0] == 1


def test_feedback_updates_the_error_monitor(tmp_path):
    pipeline, _, _ = build(tmp_path)
    client = TestClient(create_app(pipeline))
    for _ in range(5):
        client.post("/feedback", json={"actual": 10.0, "prediction": 0.0})
    assert pipeline.errors.alarm()


def test_drift_endpoint_shape(tmp_path):
    pipeline, frame, features = build(tmp_path)
    client = TestClient(create_app(pipeline))
    for _ in range(30):
        client.post("/predict", json={"features": {name: float(frame[name].iloc[0]) for name in features}})
    body = client.get("/drift").json()
    assert "features" in body and "alarmed" in body and body["predictions"] == 30
