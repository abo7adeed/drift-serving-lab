"""Paths and thresholds."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = ROOT / "data" / "model.joblib"
LOG_PATH = ROOT / "data" / "predictions.sqlite"

DATA_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"

# Rolling window and alarm thresholds. PSI above 0.2 is the common rule of thumb
# for a shifted feature; the KS threshold is a p-value, and the error monitor is
# relative to the validation MAE.
WINDOW = 200
PSI_THRESHOLD = 0.2
KS_P_THRESHOLD = 0.01
ERROR_MULTIPLIER = 1.5
TARGET = "CO(GT)"
