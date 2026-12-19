import zipfile

import numpy as np
import pandas as pd
import pytest

from drift_serving_lab.data import FEATURES, TARGET, load, time_split
from drift_serving_lab.model import ModelStore, train

CSV = """Date;Time;CO(GT);PT08.S1(CO);NMHC(GT);C6H6(GT);PT08.S2(NMHC);NOx(GT);PT08.S3(NOx);NO2(GT);PT08.S4(NO2);PT08.S5(O3);T;RH;AH
10/03/2004;18.00.00;2,6;1360;150;11,9;1046;166;1056;113;1692;1268;13,6;48,9;0,7578
10/03/2004;19.00.00;2,0;1292;112;9,4;955;103;1174;92;1559;972;13,3;47,7;0,7255
10/03/2004;20.00.00;-200;1402;88;9,0;939;131;1140;114;1555;1074;11,9;54,0;0,7502
11/03/2004;04.00.00;0,6;751;2;1,6;428;34;1090;28;678;540;7,5;80,3;0,4936
11/03/2004;05.00.00;0,3;727;2;1,3;384;23;1205;22;624;497;6,3;85,0;0,4482
"""


def make_zip(tmp_path):
    path = tmp_path / "air.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("AirQualityUCI.csv", CSV)
    return path


def test_load_parses_semicolons_and_comma_decimals(tmp_path):
    dataset = load(make_zip(tmp_path))
    assert len(dataset.frame) == 4
    assert dataset.frame[TARGET].iloc[0] == pytest.approx(2.6)


def test_load_builds_a_timestamp_and_hour(tmp_path):
    dataset = load(make_zip(tmp_path))
    assert dataset.frame["timestamp"].dt.year.iloc[0] == 2004
    assert "hour" in dataset.features and "month" in dataset.features


def test_time_split_is_chronological(tmp_path):
    dataset = load(make_zip(tmp_path))
    train_frame, validation, stream = time_split(dataset, 0.5, 0.25)
    assert train_frame["timestamp"].max() <= validation["timestamp"].min()
    assert validation["timestamp"].max() <= stream["timestamp"].min()


def synthetic_frame(rows=200, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({name: rng.normal(size=rows) for name in FEATURES})
    frame["hour"] = rng.integers(0, 24, size=rows)
    frame["month"] = rng.integers(1, 13, size=rows)
    frame[TARGET] = rng.normal(size=rows)
    return frame


def test_train_reports_a_validation_mae():
    frame = synthetic_frame()
    model = train(frame.iloc[:150], frame.iloc[150:], FEATURES + ["hour", "month"], TARGET)
    assert model.validation_mae >= 0 and model.trained_rows == 150


def test_model_predicts_one_value_per_row():
    frame = synthetic_frame(50)
    model = train(frame.iloc[:40], frame.iloc[40:], FEATURES + ["hour", "month"], TARGET)
    assert model.predict(frame.iloc[40:]).shape == (10,)


def test_model_store_keeps_history():
    frame = synthetic_frame()
    first = train(frame.iloc[:100], frame.iloc[100:], FEATURES + ["hour", "month"], TARGET)
    second = train(frame.iloc[:120], frame.iloc[120:], FEATURES + ["hour", "month"], TARGET, version=2)
    store = ModelStore(current=first)
    store.promote(second)
    assert store.current.version == 2 and store.history[0].version == 1
