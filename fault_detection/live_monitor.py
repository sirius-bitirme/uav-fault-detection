"""
Live monitoring engine: turns every raw sensor line into a decision, one second at a time.

    parse line -> frozen sensor rule -> regression residual -> features of the last 20 s
    -> HI (Mahalanobis) + fault probabilities (Random Forest) -> thermal prediction (every 10 s)
    -> root cause tracking -> alarm state machine

Outside the training range
The regression depends on flight time, so beyond the longest training flight it extrapolates and its
residuals grow like a fake anomaly. From that second on the models do not decide and the state is
OUT_OF_RANGE. Physical rules stay active: the temperature limit still gives RED, a frozen sensor
still gives INVALID, and an existing RED lock is kept. The same holds
- for the whole flight if the initial voltage is outside the range seen in training,
- after a shorter time for flights that start with less charge (ModelBundle.allowed_duration).
"""

from collections import deque

import numpy as np
import pandas as pd

from fault_detection.alarm import STARTING, AlarmStateMachine
from fault_detection.dataset import INITIAL_WINDOW_S, MIN_WINDOW_ROWS, SENSORS, WINDOW_S
from fault_detection.live_root_cause import LiveRootCause
from fault_detection.model_bundle import ModelBundle
from fault_detection.regression import RESIDUAL_COLUMNS
from fault_detection.sensor_freeze import FREEZE_TOLERANCE, FREEZE_WINDOW_S
from fault_detection.thermal import FIT_WINDOW_S, WARNING, time_to_limit

THERMAL_INTERVAL_S = 10
TEMPERATURE = SENSORS.index("temperature_C")
VOLTAGE = SENSORS.index("voltage_V")

RESIDUAL_FEATURE_COLUMNS = [f"{c}_{suffix}" for suffix in ("mean", "std") for c in RESIDUAL_COLUMNS]
# Must match the feature order used in training (train.py).
FEATURE_COLUMNS = ([f"{c}_{suffix}" for suffix in ("mean", "std") for c in SENSORS]
                   + RESIDUAL_FEATURE_COLUMNS + ["flight_time_s"])


def parse_line(line: str) -> tuple[int, list[float]] | None:
    """Parse 't_us,temperature,vibration,current,voltage,sound'; None if the line is damaged."""
    parts = line.strip().split(",")
    if len(parts) != 1 + len(SENSORS):
        return None
    try:
        return int(parts[0]), [float(part) for part in parts[1:]]
    except ValueError:
        return None


class LiveMonitor:
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        for forest in bundle.classifier.forests.values():
            forest.n_jobs = 1             # parallelism only slows down single-row predictions
        self.alarm = AlarmStateMachine(bundle.classifier.thresholds, bundle.fault_codes)
        self.root_cause = LiveRootCause(bundle)

        self.measured = deque(maxlen=WINDOW_S)
        self.residuals = deque(maxlen=WINDOW_S)
        self.freeze_window = deque(maxlen=FREEZE_WINDOW_S)
        self.thermal_times = deque(maxlen=FIT_WINDOW_S)
        self.thermal_temperatures = deque(maxlen=FIT_WINDOW_S)
        self.has_thermal_warning = False
        self.last_thermal_check = -np.inf

        self.first_t_us: int | None = None
        self.last_t_us: int | None = None
        self.initial_samples: list[list[float]] = []
        self.is_voltage_covered = True
        self.max_duration_s = bundle.max_duration_s
        self.damaged_lines = 0

    def process(self, line: str) -> dict | None:
        """
        Process one line and return the row of the flight recording, or None for a damaged line.
        The keys are the CSV columns of the recordings.
        """
        parsed = parse_line(line)
        if parsed is None:
            self.damaged_lines += 1
            return None
        t_us, values = parsed
        t, is_clock_frozen = self._advance_clock(t_us)
        initial_temperature, initial_voltage = self._update_initial_conditions(t, values)

        self.freeze_window.append(values)
        is_channel_frozen = (len(self.freeze_window) == FREEZE_WINDOW_S
                             and (np.ptp(self.freeze_window, axis=0) < FREEZE_TOLERANCE).any())
        is_invalid = bool(is_channel_frozen or is_clock_frozen)

        row = {"t_s": round(t, 3), **dict(zip(SENSORS, values))}
        if not self.is_voltage_covered or t > self.max_duration_s:
            state, code = self.alarm.step_out_of_range(values[TEMPERATURE], is_invalid)
            return {**row, "HI": np.nan, "state": state, "fault_code": code, "out_of_range": True,
                    "root_explanation": self._out_of_range_reason(initial_voltage)}

        residual = self._residual(t, values, initial_temperature, initial_voltage)
        self.measured.append(values)
        self.residuals.append(residual)
        codes = self.bundle.fault_codes
        row |= {"HI": 100.0, "state": STARTING, "fault_code": 0, **{f"P_{code}": 0.0 for code in codes}}
        if len(self.measured) < MIN_WINDOW_ROWS:
            return row

        features = self._features(t)
        residual_features = features[RESIDUAL_FEATURE_COLUMNS]
        hi = float(self.bundle.health_index.score(residual_features)[0])
        probabilities = self.bundle.classifier.probabilities(features)[0]
        self._update_thermal(t, values[TEMPERATURE])
        if not is_invalid:                           # frozen data must not reach the root cause layer
            row |= self.root_cause.step(t, self.bundle.health_index.standardize(residual_features),
                                        measured=values, residual=residual)
        state, code = self.alarm.step(probabilities, hi, values[TEMPERATURE], is_invalid,
                                      self.has_thermal_warning, is_unknown=row.get("unknown", False))
        return row | {"HI": round(hi, 1), "state": state, "fault_code": code,
                      **{f"P_{code}": round(float(p), 3) for code, p in zip(codes, probabilities)}}

    def _advance_clock(self, t_us: int) -> tuple[float, bool]:
        """Seconds since the first line, and whether the board clock failed to advance."""
        if self.first_t_us is None:
            self.first_t_us = self.last_t_us = t_us
            return 0.0, False
        is_frozen = t_us <= self.last_t_us
        self.last_t_us = max(t_us, self.last_t_us)
        return (self.last_t_us - self.first_t_us) / 1e6, is_frozen

    def _update_initial_conditions(self, t: float, values: list[float]) -> tuple[float, float]:
        """Initial temperature and voltage, defined exactly as in training (mean of the first seconds)."""
        if t < INITIAL_WINDOW_S:
            self.initial_samples.append(values)
        initial = np.array(self.initial_samples)
        temperature, voltage = float(np.mean(initial[:, TEMPERATURE])), float(np.mean(initial[:, VOLTAGE]))
        if t >= INITIAL_WINDOW_S:
            self.is_voltage_covered = self.bundle.covers_voltage(voltage)
            self.max_duration_s = self.bundle.allowed_duration(voltage)
        return temperature, voltage

    def _residual(self, t: float, values: list[float], initial_temperature: float,
                  initial_voltage: float) -> np.ndarray:
        row = pd.DataFrame([values], columns=SENSORS).assign(
            flight_time_s=t, initial_temperature_C=initial_temperature, initial_voltage_V=initial_voltage)
        return self.bundle.regression.residuals(row).values[0]

    def _features(self, t: float) -> pd.DataFrame:
        """Same definition as dataset.window_features(), hence ddof=1."""
        measured, residuals = np.array(self.measured), np.array(self.residuals)
        values = np.concatenate([measured.mean(0), measured.std(0, ddof=1),
                                 residuals.mean(0), residuals.std(0, ddof=1), [t]])
        return pd.DataFrame([values], columns=FEATURE_COLUMNS)

    def _update_thermal(self, t: float, temperature: float) -> None:
        self.thermal_times.append(t)
        self.thermal_temperatures.append(temperature)
        if t - self.last_thermal_check >= THERMAL_INTERVAL_S:
            decision, _ = time_to_limit(np.array(self.thermal_times), np.array(self.thermal_temperatures))
            self.has_thermal_warning, self.last_thermal_check = decision == WARNING, t

    def _out_of_range_reason(self, initial_voltage: float) -> str:
        if not self.is_voltage_covered:
            low, high = self.bundle.initial_voltage_range
            return (f"Outside the training range (initial voltage {initial_voltage:.2f} V, in training "
                    f"{low:.2f} - {high:.2f} V), no decision is made.")
        return (f"Outside the training range (longest training flight with this initial voltage: "
                f"{self.max_duration_s:.0f} s), no decision is made.")
