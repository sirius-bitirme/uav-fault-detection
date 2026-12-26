"""
Step 0: load labelled flights, split them by flight and extract sliding-window features.

Why split by flight?
Consecutive rows of a flight are almost identical. A row-wise split would leak near copies of
training rows into the test set and inflate the scores, so all rows of a flight go to exactly one
of the training, calibration and test sets.

Fault codes and names are never hard coded; they are read from the data:
- fault_<code> columns (0/1): is that fault present in this second? Several can be 1 at once.
- fault_name: the name of the fault in rows with a single fault.
Older files that only have the fault_class column are supported: fault_<code> is derived from it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SENSORS = ["temperature_C", "vibration_g", "current_A", "voltage_V", "sound_dB"]
WINDOW_S = 20           # sliding window length (data is 1 Hz, so 20 rows)
MIN_WINDOW_ROWS = 5     # features are undefined before this many rows
INITIAL_WINDOW_S = 5    # the first seconds that define the initial temperature and voltage


def fault_codes_in(df: pd.DataFrame) -> list[int]:
    """Fault codes present in the data, taken from the fault_<number> columns."""
    return sorted(int(c.split("_")[1]) for c in df.columns
                  if c.startswith("fault_") and c.split("_")[1].isdigit())


def label_matrix(df: pd.DataFrame, fault_codes: list[int]) -> np.ndarray:
    """Boolean label matrix of shape (rows, faults)."""
    return np.column_stack([df[f"fault_{code}"].values.astype(bool) for code in fault_codes])


def read_fault_names(df: pd.DataFrame, fault_codes: list[int]) -> dict[int, str]:
    """Code -> name, from the fault_name column of rows where only that fault is present."""
    labels = label_matrix(df, fault_codes)
    is_single_fault = labels.sum(axis=1) == 1
    names = {}
    for i, code in enumerate(fault_codes):
        rows = (df.loc[is_single_fault & labels[:, i], "fault_name"] if "fault_name" in df.columns
                else pd.Series(dtype=str))
        names[code] = rows.mode().iloc[0] if len(rows) else f"Fault {code}"
    return names


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read a labelled flight CSV and add the condition columns used by the regression."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values(["flight_id", "timestamp"]).reset_index(drop=True)
    # Battery discharge and heating depend on the time since take-off (throttle is constant),
    # so this is the main condition of the regression.
    start = df.groupby("flight_id")["timestamp"].transform("min")
    df["flight_time_s"] = (df["timestamp"] - start).dt.total_seconds()
    # The first seconds stand in for two quantities that are not measured: ambient temperature and
    # initial battery charge. Without them a cold day or a half-full battery would look like a fault.
    first_rows = df[df["flight_time_s"] < INITIAL_WINDOW_S].groupby("flight_id")
    df["initial_temperature_C"] = df["flight_id"].map(first_rows["temperature_C"].mean())
    df["initial_voltage_V"] = df["flight_id"].map(first_rows["voltage_V"].mean())
    if "fault_class" in df.columns and not fault_codes_in(df):     # older single-label format
        for code in sorted(set(df["fault_class"]) - {0}):
            df[f"fault_{int(code)}"] = (df["fault_class"] == code).astype(int)
    return df


def build_flight_frame(time_s: np.ndarray, sensor_values: np.ndarray) -> pd.DataFrame:
    """Turn one unlabelled flight into the table layout the models expect."""
    df = pd.DataFrame(np.asarray(sensor_values, float), columns=SENSORS)
    df["flight_id"] = 1
    df["flight_time_s"] = np.asarray(time_s, float) - float(time_s[0])
    is_initial = df["flight_time_s"] < INITIAL_WINDOW_S
    df["initial_temperature_C"] = df.loc[is_initial, "temperature_C"].mean()
    df["initial_voltage_V"] = df.loc[is_initial, "voltage_V"].mean()
    return df


def split_by_flight(df: pd.DataFrame, test_ratio: float = 0.2, calibration_ratio: float = 0.2,
                    seed: int = 0) -> tuple[list[int], list[int], list[int]]:
    """
    Split flight ids into training, calibration and locked test sets.

    The split is stratified by the set of faults seen in the flight (e.g. "2+4" for a chained
    flight), so every set contains every kind of flight. Probabilities and thresholds are tuned on
    the calibration set only; the test set is looked at once, at the very end.
    """
    rng = np.random.default_rng(seed)
    fault_codes = fault_codes_in(df)
    flight_kind = df.groupby("flight_id")[[f"fault_{code}" for code in fault_codes]].max().apply(
        lambda row: "+".join(str(code) for code, seen in zip(fault_codes, row) if seen) or "0", axis=1)
    training, calibration, test = [], [], []
    for _, flights in flight_kind.groupby(flight_kind):
        ids = rng.permutation(flights.index.values)
        n_test = max(1, round(len(ids) * test_ratio))
        n_calibration = max(1, round(len(ids) * calibration_ratio))
        test += list(ids[:n_test])
        calibration += list(ids[n_test:n_test + n_calibration])
        training += list(ids[n_test + n_calibration:])
    return sorted(training), sorted(calibration), sorted(test)


def window_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Mean and standard deviation of the last WINDOW_S seconds for every row.

    The window only looks back, because there is no future data in real time. The mean captures a
    change in level and the deviation a change in ripple: phase asymmetry, for example, barely moves
    the mean current but clearly increases its deviation.
    """
    rolling = df.groupby("flight_id")[columns].rolling(WINDOW_S, min_periods=MIN_WINDOW_ROWS)
    mean = rolling.mean().reset_index(level=0, drop=True)
    std = rolling.std().reset_index(level=0, drop=True)
    mean.columns = [f"{c}_mean" for c in columns]
    std.columns = [f"{c}_std" for c in columns]
    return pd.concat([mean, std], axis=1)
