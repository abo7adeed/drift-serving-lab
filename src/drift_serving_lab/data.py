"""Air Quality UCI: a real sensor dataset with a real drift problem.

The file is a 2004-2005 hourly record from an Italian city. It uses semicolons,
comma decimals and -200 for missing values, which is why the loader cleans it
explicitly instead of trusting a default CSV parser.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, DATA_URL, TARGET

FEATURES = [
    "PT08.S1(CO)",
    "NMHC(GT)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]


@dataclass(frozen=True)
class Dataset:
    frame: pd.DataFrame
    features: list[str]
    target: str


def download(destination: Path = DATA_DIR / "air+quality.zip", url: str = DATA_URL) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    if not payload:
        raise RuntimeError(f"empty response from {url}")
    destination.write_bytes(payload)
    return destination


def load(path: Path | None = None) -> Dataset:
    path = path or download()
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        raw = archive.read(name)
    frame = pd.read_csv(io.BytesIO(raw), sep=";", decimal=",", na_values=["-200"], encoding="latin-1")
    frame.columns = [column.strip() for column in frame.columns]
    frame["timestamp"] = pd.to_datetime(
        frame["Date"].astype(str) + " " + frame["Time"].astype(str), format="%d/%m/%Y %H.%M.%S", errors="coerce"
    )
    frame = frame.dropna(subset=["timestamp", TARGET])
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    frame["hour"] = frame["timestamp"].dt.hour
    frame["month"] = frame["timestamp"].dt.month
    features = FEATURES + ["hour", "month"]
    frame[features] = frame[features].fillna(frame[features].median())
    return Dataset(frame=frame, features=features, target=TARGET)


def time_split(dataset: Dataset, train_fraction: float = 0.6, validation_fraction: float = 0.2):
    """Chronological split: a random split would leak the future into training."""
    n = len(dataset.frame)
    train_end = int(n * train_fraction)
    validation_end = int(n * (train_fraction + validation_fraction))
    train = dataset.frame.iloc[:train_end]
    validation = dataset.frame.iloc[train_end:validation_end]
    stream = dataset.frame.iloc[validation_end:]
    return train, validation, stream
