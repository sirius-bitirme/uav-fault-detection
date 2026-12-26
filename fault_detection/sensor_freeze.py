"""
Step 4: frozen sensors (F04), a rule rather than a model.

A frozen sensor is defined exactly, so there is nothing to learn:
- frozen channel : the value did not change at all in the last FREEZE_WINDOW_S seconds
- frozen clock   : the timestamp did not advance
Either one makes the row INVALID. The rule runs before the models, because a model fed with frozen
data produces meaningless results.

Real freezes are never provoked in flight; inject_freeze() creates them in a copy of a recording.
"""

import pandas as pd

from fault_detection.dataset import SENSORS

FREEZE_WINDOW_S = 5
FREEZE_TOLERANCE = 1e-9
TIME_CHANNEL = "timestamp"      # freezing this "channel" repeats the last packet, clock included


def freeze_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Per-row flags: one per channel, one for the clock, and "invalid" for any of them."""
    flights = df.groupby("flight_id")
    # max - min instead of std: the rolling std in pandas is not exactly zero for constant values
    # such as 15 V, while max and min are exact.
    window = flights[SENSORS].rolling(FREEZE_WINDOW_S, min_periods=FREEZE_WINDOW_S)
    spread = (window.max() - window.min()).reset_index(level=0, drop=True)
    flags = spread < FREEZE_TOLERANCE
    flags.columns = [f"frozen_{sensor}" for sensor in SENSORS]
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
