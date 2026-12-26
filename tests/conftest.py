"""Shared fixture: a small but complete model, trained once per test session."""

import pytest

from fault_detection.dataset import load_dataset
from fault_detection.paths import DATASET_PATH
from fault_detection.text_report import TextReport
from train import train

FLIGHTS_PER_KIND = 6
PHASE, THERMAL = "Phase resistance asymmetry", "Thermal stress in ESC and motor"


@pytest.fixture(scope="session")
def bundle():
    """Healthy and single-fault flights plus one kind of chain, with small forests."""
    df = load_dataset(DATASET_PATH)
    last_name = df.groupby("flight_id")["fault_name"].last()
    is_used = ~last_name.str.contains("+", regex=False) | (last_name == f"{PHASE}+{THERMAL}")
    flight_ids = [flight_id for _, group in last_name[is_used].groupby(last_name[is_used])
                  for flight_id in group.index[:FLIGHTS_PER_KIND]]
    trained, _ = train(df[df["flight_id"].isin(flight_ids)].copy(), TextReport(), n_trees=20)
    return trained
