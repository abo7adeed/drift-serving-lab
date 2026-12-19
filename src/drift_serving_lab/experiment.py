"""Inject drift into a real stream and measure what the monitors cost.

The stream is the held-out tail of the Air Quality data, in time order. The first
part is stationary and measures false alarms. Then a sensor-style drift is
injected: one input is scaled, the way a degrading sensor scales its reading.
Detection delay is counted in requests after the drift starts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RESULTS_DIR, WINDOW
from .data import Dataset, load, time_split
from .drift import ErrorMonitor, FeatureMonitor
from .model import ModelStore, train
from .service import Pipeline

DRIFT_FEATURE = "NOx(GT)"
DRIFT_FACTOR = 2.5
STATIONARY_ROWS = 600
DRIFTED_ROWS = 400
WARMUP = 300
MONITOR_EVERY = 5


@dataclass
class StreamResult:
    detection: dict[str, int | None]
    false_alarms: dict[str, int]
    mae: dict[str, float]
    retrains: int
    drift_start: int


def build_pipeline(dataset: Dataset, train_frame: pd.DataFrame, validation: pd.DataFrame, reference_rows: pd.DataFrame) -> Pipeline:
    model = train(train_frame, validation, dataset.features, dataset.target)
    # The reference is a warm-up slice of the stream, not the training set: the
    # question is whether a monitor notices a change from the recent past, and a
    # training set from two years earlier is a different distribution already.
    reference = {name: reference_rows[name].to_numpy(dtype=float) for name in dataset.features}
    return Pipeline(
        store=ModelStore(current=model),
        monitor=FeatureMonitor(reference=reference),
        errors=ErrorMonitor(baseline_mae=model.validation_mae),
        log_path=RESULTS_DIR / "predictions.sqlite",
        log_predictions=False,
    )


def run_stream(dataset: Dataset, stream: pd.DataFrame, retrain_on_alarm: bool = True) -> StreamResult:
    train_frame, validation, _ = time_split(dataset)
    warmup = stream.iloc[:WARMUP]
    pipeline = build_pipeline(dataset, train_frame, validation, warmup)
    drifted = stream.iloc[: STATIONARY_ROWS + DRIFTED_ROWS].copy()
    drifted.loc[drifted.index[STATIONARY_ROWS:], DRIFT_FEATURE] = (
        drifted.loc[drifted.index[STATIONARY_ROWS:], DRIFT_FEATURE] * DRIFT_FACTOR
    )

    detection: dict[str, int | None] = {"psi": None, "ks": None, "error": None}
    false_alarms = {"psi": 0, "ks": 0, "error": 0}
    mae_window: list[float] = []
    pre_retrain_errors: list[float] = []
    post_retrain_errors: list[float] = []
    retrains = 0
    retrained_at: int | None = None

    for index, (_, row) in enumerate(drifted.iterrows()):
        features = {name: float(row[name]) for name in dataset.features}
        prediction = pipeline.predict(features)
        error = abs(float(row[dataset.target]) - prediction)
        pipeline.feedback(float(row[dataset.target]), prediction)
        mae_window.append(error)

        if index % MONITOR_EVERY and index >= STATIONARY_ROWS:
            continue
        if index < STATIONARY_ROWS:
            if index < WARMUP + WINDOW:
                continue
            if pipeline.monitor.psi_alarm():
                false_alarms["psi"] += 1
            if pipeline.monitor.ks_alarm():
                false_alarms["ks"] += 1
            if pipeline.errors.alarm():
                false_alarms["error"] += 1
            continue

        position = index - STATIONARY_ROWS
        pre_retrain_errors.append(error)
        if detection["psi"] is None and pipeline.monitor.psi_alarm():
            detection["psi"] = position
        if detection["ks"] is None and pipeline.monitor.ks_alarm():
            detection["ks"] = position
        if detection["error"] is None and pipeline.errors.alarm():
            detection["error"] = position

        if retrain_on_alarm and retrained_at is None and pipeline.monitor.psi_alarm():
            recent = drifted.iloc[max(0, index - WINDOW): index + 1]
            pipeline.retrain(recent, notes="triggered by PSI alarm")
            retrains += 1
            retrained_at = position
        if retrained_at is not None and position > retrained_at:
            post_retrain_errors.append(error)

    def mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    stationary_mae = mean(mae_window[:STATIONARY_ROWS])
    return StreamResult(
        detection=detection,
        false_alarms=false_alarms,
        mae={
            "stationary": round(stationary_mae, 4),
            "drifted_before_retrain": round(mean(pre_retrain_errors[:100]), 4),
            "drifted_after_retrain": round(mean(post_retrain_errors), 4),
        },
        retrains=retrains,
        drift_start=STATIONARY_ROWS,
    )


def run(dataset: Dataset | None = None) -> dict[str, object]:
    dataset = dataset or load()
    train_frame, validation, stream = time_split(dataset)
    result = run_stream(dataset, stream)
    evaluated = max(1, STATIONARY_ROWS - WARMUP - WINDOW)
    per_1000 = {name: round(count / evaluated * 1000, 2) for name, count in result.false_alarms.items()}
    usable = {name: rate < 500 for name, rate in per_1000.items()}
    detection = {
        name: (result.detection[name] if usable[name] else None) for name in result.detection
    }
    notes = {
        name: (
            "not measurable: the monitor alarmed on every stationary row, so it cannot separate drift from the daily cycle"
            if not usable[name]
            else "measured on the drifted segment"
        )
        for name in usable
    }
    payload = {
        "dataset": {
            "rows": int(len(dataset.frame)),
            "train_rows": int(len(train_frame)),
            "validation_rows": int(len(validation)),
            "stream_rows": int(len(stream)),
            "stationary_rows": STATIONARY_ROWS,
            "drift_feature": DRIFT_FEATURE,
            "drift_factor": DRIFT_FACTOR,
        },
        "baseline_validation_mae": round(train(train_frame, validation, dataset.features, dataset.target).validation_mae, 4),
        "detection_delay_requests": detection,
        "monitor_notes": notes,
        "false_alarms_stationary": result.false_alarms,
        "false_alarms_per_1000": per_1000,
        "mae": result.mae,
        "retrains": result.retrains,
        "window": WINDOW,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "drift_report.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
