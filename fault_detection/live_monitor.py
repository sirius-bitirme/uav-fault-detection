"""
Live monitoring engine: turns every raw sensor line into a decision, one second at a time.

    parse line -> frozen sensor rule -> regression residual -> features of the last 20 s
    -> HI (Mahalanobis) + fault probabilities (Random Forest) -> thermal prediction (every 10 s)
    -> root cause tracking -> alarm state machine

Frozen sensors
A frozen sensor is reported in every row (frozen_sensors, sensor_warning), whatever the alarm state is,
and its data is left out of every fault decision (sensor_mask.py). The warning does not latch: it
clears once the sensor has delivered WINDOW_S fresh readings, because then its data is used again.
If the board clock or every sensor is frozen there is nothing left to decide on: the state is INVALID.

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
from fault_detection.sensor_freeze import TIME_CHANNEL, FreezeDetector
from fault_detection.sensor_mask import SensorMask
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
        self.freeze = FreezeDetector()
        self.mask: SensorMask | None = None          # set while a sensor is frozen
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

        frozen = self.freeze.step(t, values, is_clock_frozen)
        self._update_mask(tuple(sensor for sensor in SENSORS if sensor in frozen))

        row = {"t_s": round(t, 3), **dict(zip(SENSORS, values)),
               "frozen_sensors": ", ".join(frozen), "sensor_warning": self._sensor_warning()}
        if not self.is_voltage_covered or t > self.max_duration_s:
            state, code = self.alarm.step_out_of_range(values[TEMPERATURE], bool(frozen))
            return {**row, "HI": np.nan, "state": state, "fault_code": code, "out_of_range": True,
                    "root_explanation": self._out_of_range_reason(initial_voltage)}

        codes = self.bundle.fault_codes
        if is_clock_frozen or (self.mask and self.mask.lost.all()):
            # Repeated data is not a measurement: the windows and the root cause layer do not see it.
            state, code = self.alarm.step_out_of_range(values[TEMPERATURE], is_invalid=True)
            return row | {"HI": np.nan, "state": state, "fault_code": code, **{f"P_{c}": np.nan for c in codes}}

        residual = self._residual(t, values, initial_temperature, initial_voltage)
        self.measured.append(values)
        self.residuals.append(residual)
        row |= {"HI": 100.0, "state": STARTING, "fault_code": 0, **{f"P_{code}": 0.0 for code in codes}}
        if len(self.measured) < MIN_WINDOW_ROWS:
            return row

        features = self._features(t)
        residual_features = features[RESIDUAL_FEATURE_COLUMNS]
        standardized = self.bundle.health_index.standardize(residual_features)
        hi = self._health_index(residual_features, standardized)
        probabilities = self.bundle.classifier.probabilities(features)[0]
        if self.mask:
            is_low = probabilities < 0.5 * self.alarm.thresholds         # "absent" needs no support
            is_usable = self.mask.is_judged & (is_low | self.mask.is_supported(standardized))
            probabilities = np.where(is_usable, probabilities, np.nan)
            is_lost = self.mask.lost[:len(SENSORS)]
            values, residual = np.where(is_lost, np.nan, values), np.where(is_lost, np.nan, residual)
        if np.isfinite(values[TEMPERATURE]):         # otherwise the last thermal decision is kept
            self._update_thermal(t, values[TEMPERATURE])
        row |= self.root_cause.step(t, standardized, measured=values, residual=residual, mask=self.mask)
        # The limit is still checked with a frozen temperature: its last value was a real measurement.
        state, code = self.alarm.step(probabilities, hi, row["temperature_C"], is_invalid=False,
                                      has_thermal_warning=self.has_thermal_warning,
                                      is_unknown=row["unknown"], has_frozen_sensor=self.mask is not None)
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

    def _update_mask(self, lost_sensors: tuple[str, ...]) -> None:
        if lost_sensors != (self.mask.lost_sensors if self.mask else ()):
            self.mask = SensorMask(self.bundle, lost_sensors) if lost_sensors else None

    def not_judged(self) -> list[int]:
        """Faults that cannot be judged without the frozen sensors."""
        return [code for code, is_judged in zip(self.bundle.fault_codes, self.mask.is_judged)
                if not is_judged] if self.mask else []

    def _sensor_warning(self) -> str:
        """Operator text, independent of the alarm state; empty if every sensor is alive."""
        if not self.freeze.frozen:
            return ""
        text = "SENSOR FROZEN: " + ", ".join(f"{'board clock' if channel == TIME_CHANNEL else channel} since second "
                                              f"{since:.0f}" for channel, since in self.freeze.frozen.items())
        faults = [self.bundle.fault_names[code] for code in self.not_judged()]
        return f"{text}. Not judged meanwhile: {', '.join(faults)}" if faults else text

    def _health_index(self, residual_features: pd.DataFrame, standardized: np.ndarray) -> float:
        health_index = self.bundle.health_index
        if self.mask is None:
            return float(health_index.score(residual_features)[0])
        filled = health_index.scaler.inverse_transform(self.mask.healthy_guess(standardized))
        return float(health_index.score(pd.DataFrame(filled, columns=residual_features.columns))[0])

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
        raw = np.concatenate([measured.mean(0), measured.std(0, ddof=1)])
        residual = np.concatenate([residuals.mean(0), residuals.std(0, ddof=1)])
        if self.mask:
            raw, residual = self.mask.classifier_input(raw, residual, expected=measured - residuals)
        values = np.concatenate([raw, residual, [t]])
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
