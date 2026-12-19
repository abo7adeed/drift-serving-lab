"""A small prediction service with drift monitoring built in.

The service is deliberately boring: one model, one endpoint that predicts, one
that takes the delayed label, and one that reports drift. Everything the drift
experiment measures runs through the same Pipeline class the API wraps, so the
numbers are about this code, not a simulation of it.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import LOG_PATH
from .drift import ErrorMonitor, FeatureMonitor
from .model import Model, ModelStore, train


@dataclass
class Pipeline:
    store: ModelStore
    monitor: FeatureMonitor
    errors: ErrorMonitor
    log_path: Path = LOG_PATH
    log_predictions: bool = True
    predictions: int = 0
    retrains: int = 0
    alarms: int = 0
    last_reason: str = ""
    feedback_log: list[dict[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.log_path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "model_version INTEGER, prediction REAL, features TEXT)"
            )

    @property
    def model(self) -> Model:
        return self.store.current

    def predict(self, features: dict[str, float]) -> float:
        row = pd.DataFrame([features])
        missing = [name for name in self.model.features if name not in row.columns]
        if missing:
            raise ValueError(f"missing features: {', '.join(missing)}")
        value = float(self.model.predict(row)[0])
        self.monitor.observe(features)
        self.predictions += 1
        if self.log_predictions:
            with sqlite3.connect(self.log_path) as connection:
                connection.execute(
                    "INSERT INTO predictions (model_version, prediction, features) VALUES (?, ?, ?)",
                    [self.model.version, value, str(features)],
                )
        alarmed, reason = self.monitor.alarmed()
        if alarmed:
            self.alarms += 1
            self.last_reason = reason
        return value

    def feedback(self, actual: float, prediction: float) -> None:
        self.errors.observe(actual - prediction)
        self.feedback_log.append({"actual": actual, "prediction": prediction})

    def retrain(self, rows: pd.DataFrame, notes: str = "") -> Model:
        """Retrain on recent labelled traffic, holding out the last fifth."""
        cut = max(1, int(len(rows) * 0.8))
        model = train(
            rows.iloc[:cut],
            rows.iloc[cut:] if len(rows) - cut > 5 else rows.iloc[:cut],
            self.model.features,
            "CO(GT)",
            version=self.model.version + 1,
            notes=notes or "retrained on recent labelled traffic",
        )
        self.store.promote(model)
        self.retrains += 1
        self.errors = ErrorMonitor(baseline_mae=model.validation_mae)
        return model

    def drift_report(self) -> dict[str, object]:
        scores = self.monitor.scores()
        alarmed, reason = self.monitor.alarmed()
        return {
            "model_version": self.model.version,
            "predictions": self.predictions,
            "alarmed": alarmed,
            "reason": reason,
            "features": {
                name: {key: round(value, 4) for key, value in values.items()} for name, values in scores.items()
            },
            "error_alarm": self.errors.alarm(),
        }


class PredictRequest(BaseModel):
    features: dict[str, float]


class FeedbackRequest(BaseModel):
    actual: float
    prediction: float


def create_app(pipeline: Pipeline) -> FastAPI:
    app = FastAPI(title="drift-serving-lab", version="0.1.0")

    @app.post("/predict")
    def predict(request: PredictRequest) -> dict[str, object]:
        try:
            value = pipeline.predict(request.features)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return {"prediction": value, "model_version": pipeline.model.version}

    @app.post("/feedback")
    def feedback(request: FeedbackRequest) -> dict[str, object]:
        pipeline.feedback(request.actual, request.prediction)
        return {"error_alarm": pipeline.errors.alarm()}

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "model_version": pipeline.model.version,
            "validation_mae": round(pipeline.model.validation_mae, 4),
            "predictions": pipeline.predictions,
            "retrains": pipeline.retrains,
        }

    @app.get("/drift")
    def drift() -> dict[str, object]:
        return pipeline.drift_report()

    return app
