"""
Step 4: frozen sensors (F04), a rule rather than a model.

A frozen sensor keeps repeating its last value, while a healthy one always shows some noise:
- frozen channel : the value varied by less than half a resolution step during the freeze window
- frozen clock   : the timestamp did not advance, so the whole packet is old

How long is long enough?
A healthy sensor can repeat a value by chance, and more easily if its resolution is coarse compared
to its noise (sound: 0.1 dB steps, 0.6 dB noise). For Gaussian noise the probability that n readings
in a row are equal is about q^(n-1) / sqrt(n) with q = step / (noise * sqrt(2 pi)). The window of every
sensor is the smallest n that keeps false alarms below MAX_FALSE_ALARMS_PER_HOUR. Noise and step are
measured on healthy flights and stored in data/freeze_limits.json, so the trained models are not
involved. train.py refreshes the file; without training: python -m fault_detection.sensor_freeze

Real freezes are never provoked in flight; inject_freeze() creates them in a copy of a recording.
"""

import json
from collections import deque
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from fault_detection.dataset import SENSORS, WINDOW_S, load_dataset, split_by_flight
from fault_detection.paths import DATASET_PATH, FREEZE_LIMITS_PATH

MAX_FALSE_ALARMS_PER_HOUR = 1e-3    # per sensor
MIN_FREEZE_WINDOW_S = 3
TIME_CHANNEL = "timestamp"      # freezing this "channel" repeats the last packet, clock included


# ---------------------------------------------------------------- limits measured on healthy flights
@dataclass(frozen=True)
class FreezeLimit:
    noise: float            # standard deviation from second to second in healthy flights
    step: float             # resolution: the smallest difference between two readings
    window_s: int           # this many unchanged readings mean "frozen"

    @property
    def tolerance(self) -> float:
        """Readings closer together than this are the same reading."""
        return self.step / 2


def false_alarms_per_hour(noise: float, step: float, window_s: int) -> float:
    """How often a healthy sensor shows window_s equal readings in a row by chance (one reading per second)."""
    same = min(step / (noise * np.sqrt(2 * np.pi)), 1.0)
    return float(3600 * same ** (window_s - 1) / np.sqrt(window_s))


def measure_freeze_limits(healthy_rows: pd.DataFrame) -> dict[str, FreezeLimit]:
    limits = {}
    for sensor in SENSORS:
        # Differences remove slow trends such as heating and battery discharge.
        noise = float(healthy_rows.groupby("flight_id")[sensor].diff().std() / np.sqrt(2))
        step = float(np.diff(np.unique(healthy_rows[sensor].round(6))).min().round(6))
        window = next((n for n in range(MIN_FREEZE_WINDOW_S, WINDOW_S)
                       if false_alarms_per_hour(noise, step, n) <= MAX_FALSE_ALARMS_PER_HOUR), WINDOW_S)
        limits[sensor] = FreezeLimit(round(noise, 5), step, window)
    return limits


def save_freeze_limits(df: pd.DataFrame, path: Path = FREEZE_LIMITS_PATH) -> dict[str, FreezeLimit]:
    """Measure on the healthy rows of the training and calibration flights; the test set stays untouched."""
    _, _, test_ids = split_by_flight(df)
    limits = measure_freeze_limits(df[(df["healthy"] == 1) & ~df["flight_id"].isin(test_ids)])
    path.write_text(json.dumps({sensor: asdict(limit) for sensor, limit in limits.items()}, indent=2) + "\n",
                    encoding="utf-8")
    load_freeze_limits.cache_clear()
    return limits


@lru_cache
def load_freeze_limits(path: Path = FREEZE_LIMITS_PATH) -> dict[str, FreezeLimit]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Create it first: python -m fault_detection.sensor_freeze")
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {sensor: FreezeLimit(**stored[sensor]) for sensor in SENSORS}


# ---------------------------------------------------------------- live
class FreezeDetector:
    """
    Call step() once per line. `frozen` maps every frozen channel to the second it froze.

    A sensor is released only after WINDOW_S readings without a freeze: until then the feature
    window still contains frozen values. This also keeps a stuttering sensor from toggling the warning.
    """

    def __init__(self, limits: dict[str, FreezeLimit] | None = None):
        self.limits = limits or load_freeze_limits()
        self.history = {sensor: deque(maxlen=limit.window_s) for sensor, limit in self.limits.items()}
        self.times = deque(maxlen=max(limit.window_s for limit in self.limits.values()))
        self.readings_since_freeze: dict[str, int] = {}
        self.frozen: dict[str, float] = {}

    def step(self, t: float, values: list[float], is_clock_frozen: bool) -> dict[str, float]:
        if is_clock_frozen:                 # an old packet says nothing new about the sensors
            self.frozen.setdefault(TIME_CHANNEL, t)
            return self.frozen
        self.frozen.pop(TIME_CHANNEL, None)
        self.times.append(t)
        for sensor, value in zip(SENSORS, values):
            history, limit = self.history[sensor], self.limits[sensor]
            history.append(value)
            if len(history) == limit.window_s and max(history) - min(history) < limit.tolerance:
                self.frozen.setdefault(sensor, self.times[-limit.window_s])
                self.readings_since_freeze[sensor] = 0
            elif sensor in self.frozen:
                self.readings_since_freeze[sensor] += 1
                if self.readings_since_freeze[sensor] >= WINDOW_S:
                    del self.frozen[sensor]
        return self.frozen


def freeze_warning(freezes: list["SensorFreeze"], not_judged: list[str]) -> str:
    """Operator text of the live monitoring and of the post-flight report; empty without a freeze."""
    if not freezes:
        return ""
    text = "SENSOR FROZEN: " + ", ".join(
        f"{'board clock' if freeze.channel == TIME_CHANNEL else freeze.channel} since second {freeze.start_s:.0f}"
        + ("" if freeze.end_s is None else f" until second {freeze.end_s:.0f}") for freeze in freezes)
    return f"{text}. Not judged meanwhile: {', '.join(not_judged)}" if not_judged else text


# ---------------------------------------------------------------- recorded flights
@dataclass
class SensorFreeze:
    channel: str
    start_s: float
    end_s: float | None = None          # first second with usable data again; None if it stayed frozen


def frozen_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the live rule over one recorded flight (dataset.build_flight_frame). One boolean column per
    sensor and one for the clock. In hindsight a sensor is marked from its first frozen reading on and
    not only from the second the rule noticed it, until the live monitoring would use it again.
    """
    detector = FreezeDetector()
    t, values = df["flight_time_s"].values, df[SENSORS].values
    channels = [*SENSORS, TIME_CHANNEL]
    frozen = np.zeros((len(df), len(channels)), bool)
    latest = -np.inf
    for i in range(len(df)):
        for channel, since in detector.step(t[i], values[i].tolist(), is_clock_frozen=t[i] <= latest).items():
            column = channels.index(channel)
            frozen[i, column] = True
            if channel != TIME_CHANNEL and not frozen[i - 1, column]:
                frozen[:i, column] |= t[:i] >= since
        latest = max(latest, t[i])
    return pd.DataFrame(frozen, columns=channels, index=df.index)


def list_freezes(t: np.ndarray, frozen: pd.DataFrame) -> list[SensorFreeze]:
    """Every uninterrupted freeze in the result of frozen_rows(), in order of time."""
    freezes = []
    for channel in frozen:
        edges = np.flatnonzero(np.diff(np.r_[False, frozen[channel].values, False]))
        freezes += [SensorFreeze(channel, float(t[start]), float(t[end]) if end < len(t) else None)
                    for start, end in zip(edges[::2], edges[1::2])]
    return sorted(freezes, key=lambda freeze: freeze.start_s)


def freeze_flags(df: pd.DataFrame, limits: dict[str, FreezeLimit] | None = None) -> pd.DataFrame:
    """Per-row flags: one per channel, one for the clock, and "invalid" for any of them."""
    limits = limits or load_freeze_limits()
    flights = df.groupby("flight_id")
    flags = pd.DataFrame(index=df.index)
    for sensor, limit in limits.items():
        # max - min instead of std: the rolling std in pandas is not exactly zero for constant values
        # such as 15 V, while max and min are exact.
        window = flights[sensor].rolling(limit.window_s, min_periods=limit.window_s)
        flags[f"frozen_{sensor}"] = (window.max() - window.min()).reset_index(level=0, drop=True) < limit.tolerance
    flags["clock_frozen"] = flights["timestamp"].diff().dt.total_seconds() <= 0
    flags["invalid"] = flags.any(axis=1)
    return flags


def inject_freeze(flight: pd.DataFrame, channel: str, start_s: float) -> tuple[pd.DataFrame, int]:
    """Copy of a flight with one channel frozen from start_s on, and the index where it starts."""
    frozen = flight.copy()
    start = frozen.index[frozen["flight_time_s"] >= start_s][0]
    if channel == TIME_CHANNEL:
        columns = SENSORS + ["timestamp"]
        frozen.loc[start:, columns] = frozen.loc[start, columns].values
        frozen["timestamp"] = pd.to_datetime(frozen["timestamp"])
    else:
        frozen.loc[start:, channel] = frozen.loc[start, channel]
    return frozen, start


if __name__ == "__main__":
    for name, measured in save_freeze_limits(load_dataset(DATASET_PATH)).items():
        rate = false_alarms_per_hour(measured.noise, measured.step, measured.window_s)
        print(f"{name:14s} noise {measured.noise:.4f}, step {measured.step:g}, window {measured.window_s} s, "
              f"expected false alarms {rate:.1e}/h")
