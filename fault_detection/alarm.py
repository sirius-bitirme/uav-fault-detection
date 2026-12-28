"""
Step 6: alarm state machine.

Model outputs change every second, and an alarm on a single jump would flood the operator with false
alarms. Two rules prevent that:
- Persistence: a condition must hold for N seconds without interruption before the state changes.
- Hysteresis : an alarm starts at the threshold but only clears below half of it, so a value
               hovering around the threshold does not toggle the alarm.

Priority: physically critical > lock > no usable data (INVALID) > model decision.

A single frozen sensor does not stop the decisions: the models continue with the remaining sensors
(sensor_mask.py) and INVALID only replaces NORMAL, because "no problem" cannot be claimed any more.
The warning itself does not pass through this state machine, so no alarm or lock can hide it.
"""

import csv

import numpy as np
import pandas as pd

from fault_detection.paths import MAINTENANCE_ADVICE_PATH
from fault_detection.thermal import T_LIMIT_C

# State values are written to the recordings and shown to the operator.
STARTING = "STARTING"              # not enough samples for the window features yet
NORMAL = "NORMAL"
YELLOW = "YELLOW"                  # a fault probability is persistently high, or a thermal warning
RED = "RED"                        # temperature limit exceeded or a fault persisted; latches
UNKNOWN = "UNKNOWN"                # clearly not healthy, but no known fault fits
INVALID = "INVALID"                # frozen data: no alarm, but "normal" cannot be claimed either
OUT_OF_RANGE = "OUT_OF_RANGE"      # outside the training range: the models do not decide

LOCKED_BY_TEMPERATURE = "temperature"
LOCKED_BY_MODEL = "model"

YELLOW_PERSISTENCE_S = 5
RED_PERSISTENCE_S = 30
UNKNOWN_PERSISTENCE_S = 10
CLEAR_PERSISTENCE_S = 10
HI_UNKNOWN = 50        # a persistent HI below this is an anomaly even without a matching fault
HI_GATE = 100          # HI = 100 means "inside the healthy region": the classifier is ignored
HI_CLEAR = 70


def load_maintenance_advice() -> dict[int, tuple[str, str]]:
    """
    Fault code -> (risk, advice), shown to the operator only; no decision depends on it.
    A missing file or a missing row simply means that no advice is shown.
    """
    if not MAINTENANCE_ADVICE_PATH.exists():
        return {}
    with open(MAINTENANCE_ADVICE_PATH, encoding="utf-8") as f:
        return {int(row["fault_code"]): (row["risk"], row["advice"]) for row in csv.DictReader(f)}


class AlarmStateMachine:
    """Call step() once per second; it returns the current (state, fault code)."""

    def __init__(self, thresholds: dict[int, float], fault_codes: list[int]):
        self.fault_codes = list(fault_codes)
        self.thresholds = np.array([thresholds[code] for code in self.fault_codes])
        self.seconds_above = np.zeros(len(self.fault_codes))
        self.seconds_low_hi = 0
        self.seconds_calm = 0
        self.state, self.fault_code = NORMAL, 0
        self.is_locked = False
        self.lock_reason: str | None = None

    def _lock(self, fault_code: int, reason: str) -> None:
        self.state, self.fault_code = RED, fault_code
        self.is_locked, self.lock_reason = True, reason

    def _apply_physical_rules(self, temperature: float, is_invalid: bool) -> tuple[str, int] | None:
        """Rules that hold regardless of the models; None if none of them applies."""
        if self.is_locked:
            return RED, self.fault_code
        if temperature >= T_LIMIT_C:
            # A physical fact, not a diagnosis: the root cause layer names the fault behind it.
            self._lock(0, LOCKED_BY_TEMPERATURE)
            return RED, 0
        if is_invalid:
            return INVALID, 0
        return None

    def step_out_of_range(self, temperature: float, is_invalid: bool) -> tuple[str, int]:
        """Outside the training range only the physical rules decide."""
        return self._apply_physical_rules(temperature, is_invalid) or (OUT_OF_RANGE, 0)

    def step(self, probabilities: np.ndarray, hi: float, temperature: float, is_invalid: bool,
             has_thermal_warning: bool, is_unknown: bool = False,
             has_frozen_sensor: bool = False) -> tuple[str, int]:
        """
        is_invalid: there is no usable data in this second (frozen clock, or every sensor frozen).
        has_frozen_sensor: the inputs come from the remaining sensors. The probability of a fault
        that cannot be judged without the frozen one is NaN: it neither raises nor clears an alarm.
        is_unknown: the root cause layer cannot explain the deviation with known signatures. The
        fault name given by the classifier is then withdrawn. A RED lock is kept for safety; only
        the name of a model-based lock is cleared.
        """
        if is_unknown and self.lock_reason == LOCKED_BY_MODEL:
            self.fault_code = 0
        decision = self._apply_physical_rules(temperature, is_invalid)
        if decision is not None:
            return decision
        if is_unknown:
            self.seconds_above[:] = 0
            self.state, self.fault_code = UNKNOWN, 0
            return self.state, self.fault_code

        self._update_counters(probabilities, hi, has_thermal_warning)
        longest = self.seconds_above.max()
        if self.state == YELLOW and longest >= RED_PERSISTENCE_S:
            self._lock(self.fault_codes[int(np.argmax(self.seconds_above))], LOCKED_BY_MODEL)
        elif longest >= YELLOW_PERSISTENCE_S:
            self.state = YELLOW
            self.fault_code = self.fault_codes[int(np.nanargmax(probabilities - self.thresholds))]
        elif has_thermal_warning:
            self.state, self.fault_code = YELLOW, 0
        elif self.seconds_low_hi >= UNKNOWN_PERSISTENCE_S and self.state == NORMAL:
            self.state, self.fault_code = UNKNOWN, 0
        elif self.state != NORMAL and self.seconds_calm >= CLEAR_PERSISTENCE_S:
            self.state, self.fault_code = NORMAL, 0
        if has_frozen_sensor and self.state == NORMAL:
            return INVALID, 0
        return self.state, self.fault_code

    def _update_counters(self, probabilities: np.ndarray, hi: float, has_thermal_warning: bool) -> None:
        # Mahalanobis gate: two independent models must agree before there is an alarm. This is what
        # reduces false alarms the most.
        is_above = (probabilities >= self.thresholds) & (hi < HI_GATE)
        self.seconds_above = np.where(is_above, self.seconds_above + 1, 0)
        self.seconds_low_hi = self.seconds_low_hi + 1 if hi < HI_UNKNOWN else 0
        is_judged = np.isfinite(probabilities)
        is_low = (probabilities < 0.5 * self.thresholds) | ~is_judged
        is_alarm_judged = self.fault_code == 0 or is_judged[self.fault_codes.index(self.fault_code)]
        is_calm = is_low.all() and is_alarm_judged and hi >= HI_CLEAR and not has_thermal_warning
        self.seconds_calm = self.seconds_calm + 1 if is_calm else 0


def replay_alarms(flight: pd.DataFrame, probabilities: np.ndarray, thresholds: dict[int, float],
                  fault_codes: list[int]) -> tuple[list[str], list[int]]:
    """
    States and fault codes for a recorded flight, using the same state machine as the live monitor.
    flight needs the columns HI, temperature_C, invalid and thermal_warning.
    """
    machine = AlarmStateMachine(thresholds, fault_codes)
    rows = zip(probabilities, flight["HI"].values, flight["temperature_C"].values,
               flight["invalid"].values, flight["thermal_warning"].values)
    decisions = [machine.step(*row) for row in rows]
    return [state for state, _ in decisions], [code for _, code in decisions]
