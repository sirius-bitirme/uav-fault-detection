import numpy as np
import pandas as pd
import pytest

from fault_detection.dataset import fault_codes_in, load_dataset, read_fault_names, split_by_flight, window_features
from fault_detection.text_report import TextReport
from train import keep_approved_flights


def make_flights(labels_per_flight: list[int], seconds: int = 10) -> pd.DataFrame:
    """Flights in the older single-label format, one fault code per flight."""
    return pd.concat([pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=seconds, freq="s"), "flight_id": flight_id,
        "temperature_C": 20.0 + np.arange(seconds), "vibration_g": 0.3, "current_A": 12.0, "voltage_V": 16.0,
        "sound_dB": 78.0, "fault_class": code}) for flight_id, code in enumerate(labels_per_flight, start=1)])


def test_load_dataset_adds_conditions_and_reads_single_label_format(tmp_path):
    path = tmp_path / "flights.csv"
    make_flights([0, 2]).to_csv(path, index=False)
    df = load_dataset(path)
    assert fault_codes_in(df) == [2]
    assert df.groupby("flight_id")["fault_2"].max().tolist() == [0, 1]
    assert df["flight_time_s"].max() == 9
    assert (df["initial_temperature_C"] == 22.0).all()       # mean of the first five seconds


def test_fault_names_come_from_single_fault_rows():
    df = pd.DataFrame({"fault_1": [1, 1, 0], "fault_7": [0, 1, 1], "fault_name": ["A", "A+B", "B"]})
    assert read_fault_names(df, fault_codes_in(df)) == {1: "A", 7: "B"}


def test_split_keeps_flights_whole_and_covers_every_kind():
    df = make_flights([0] * 10 + [1] * 5)
    df["fault_1"] = (df["fault_class"] == 1).astype(int)
    training, calibration, test = split_by_flight(df)
    assert sorted(training + calibration + test) == list(range(1, 16))
    for ids in (training, calibration, test):
        assert any(i <= 10 for i in ids) and any(i > 10 for i in ids)


def test_window_features_only_look_back_within_the_flight():
    df = make_flights([0, 0], seconds=30)
    features = window_features(df.reset_index(drop=True), ["temperature_C"])["temperature_C_mean"]
    assert features.iloc[:4].isna().all() and features.iloc[30:34].isna().all()
    assert features.iloc[29] == pytest.approx(20 + np.arange(10, 30).mean())


def test_partly_approved_flights_are_not_used():
    df = make_flights([0, 0])
    df["approved"] = 1
    df.iloc[3, df.columns.get_loc("approved")] = 0
    assert keep_approved_flights(df, TextReport())["flight_id"].unique().tolist() == [2]
