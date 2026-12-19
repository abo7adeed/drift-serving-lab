"""The model and the versioned store the service serves from."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error


@dataclass
class Model:
    version: int
    estimator: HistGradientBoostingRegressor
    features: list[str]
    validation_mae: float
    trained_rows: int
    notes: str = ""

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(frame[self.features])


def train(train: pd.DataFrame, validation: pd.DataFrame, features: list[str], target: str, version: int = 1, notes: str = "") -> Model:
    estimator = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=13)
    estimator.fit(train[features], train[target])
    mae = float(mean_absolute_error(validation[target], estimator.predict(validation[features])))
    return Model(
        version=version,
        estimator=estimator,
        features=list(features),
        validation_mae=mae,
        trained_rows=len(train),
        notes=notes,
    )


@dataclass
class ModelStore:
    """Holds the current model and the history of retrains."""

    current: Model
    history: list[Model] = field(default_factory=list)

    def promote(self, model: Model) -> None:
        self.history.append(self.current)
        self.current = model
