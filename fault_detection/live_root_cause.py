"""
Root cause tracking during the flight, once per second and independent of the health index.

Layers: signature weights + CUSUM (early suspicion, confirmation), explained ratio (unknown
anomaly), physical FDI, agreement of both branches, and DBN filtering. The rule-based chain decision
is kept next to the DBN for comparison (rule_root).
"""

from collections import deque

import numpy as np

from fault_detection.dataset import SENSORS
from fault_detection.dbn import STEP_S
from fault_detection.model_bundle import ModelBundle
from fault_detection.physical_fdi import FLAGS, LivePhysicalFDI
from fault_detection.root_cause import (
    CUSUM_LIMIT,
    EFFECT_WINDOW_S,
    MIN_ANOMALY_SHARE,
    MIN_EXPLAINED_RATIO,
    MISMATCH_PERSISTENCE_S,
    UNKNOWN_PERSISTENCE_S,
    find_mismatches,
    sensor_contributions,
)
from fault_detection.sensor_mask import SensorMask

RULE_REFRESH_S = 10             # the rule-based chain is expensive, so it is not updated every second
DBN_ACTIVE_PROBABILITY = 0.9
DBN_ACTIVE_STEPS = 3            # 15 s without interruption
DBN_ROOT_PROBABILITY = 0.8


class LiveRootCause:
    def __init__(self, bundle: ModelBundle):
        self.model = bundle.root_cause
        self.health_index = bundle.health_index
        self.dbn = bundle.dbn
        self.fdi = LivePhysicalFDI(bundle.fdi)
        self.compatible = bundle.dbn.compatible_faults()
        n = len(self.model.fault_codes)

        self.times: list[float] = []
        self.weights: list[np.ndarray] = []
        self.recent_weights = deque(maxlen=EFFECT_WINDOW_S)
        self.recent_anomalies = deque(maxlen=EFFECT_WINDOW_S)
        self.recent_explained = deque(maxlen=EFFECT_WINDOW_S)     # anomalous seconds only

        self.cusum, self.cusum_zero_time = np.zeros(n), np.zeros(n)
        self.suspected: dict[int, float] = {}       # fault code -> estimated onset
        self.confirmed: dict[int, float] = {}
        self.rule_result = None
        self.last_rule_update = -np.inf

        self.unknown_seconds = 0
        self.unknown_since: float | None = None

        self.flags = dict.fromkeys(FLAGS, False)
        self.first_flag_time: dict[str, float] = {}

        self.dbn_step: int | None = None
        self.step_weights: list[np.ndarray] = []
        self.step_flags: list[list[bool]] = []
        self.belief = self.dbn.initial_belief()
        self.p_present, self.p_root = np.zeros(n), np.zeros(n)
        self.steps_present = np.zeros(n)
        self.dbn_active: list[int] = []

    def step(self, t: float, standardized: np.ndarray, measured: np.ndarray, residual: np.ndarray,
             mask: SensorMask | None = None) -> dict:
        """
        standardized: (1, features) residual features; measured and residual: one value per sensor.
        mask: set while a sensor is frozen; its values (NaN in measured and residual) are not used.
        Returns the columns that are added to the flight recording.
        """
        if mask is None:
            is_judged = np.ones(len(self.model.fault_codes), bool)
            weights = self.model.weights(standardized)
            explained = float(self.model.explained_ratio(standardized, weights)[0])
        else:
            is_judged = mask.is_judged
            weights = mask.weights(standardized)
            explained = mask.explained_ratio(standardized, weights)
            standardized = mask.healthy_guess(standardized)
            # Faults that cannot be judged keep their last weight. Without any evidence the Bayesian
            # network would slowly drift towards "present" or forget a fault it already knew.
            if self.weights:
                weights = np.where(is_judged, weights, self.weights[-1])
        contributions = sensor_contributions(standardized, self.health_index)[0]
        is_anomaly = bool(self.health_index.is_anomaly(standardized)[0])
        weights = weights[0]
        self.times.append(t)
        self.weights.append(weights)
        self.recent_weights.append(weights)
        self.recent_anomalies.append(is_anomaly)
        if is_anomaly:
            self.recent_explained.append(explained)

        indicators = self._update_fdi(t, measured, residual)
        median_explained = float(np.median(self.recent_explained)) if self.recent_explained else 1.0
        is_unexplained = self._update_unknown(t, median_explained)
        is_unknown = self.unknown_since is not None and is_unexplained
        self._update_cusum(t, weights, is_unexplained, is_judged)
        self._update_rules(t)
        self._update_dbn(t, weights)
        mismatches = [] if is_unknown else self._mismatches(t)

        dominant = SENSORS[int(np.argmax(contributions))] if contributions.sum() > 0 else ""
        if is_unknown:
            root, confidence = None, ""
            explanation = (f"Unknown anomaly: not explained by the faults seen in training "
                           f"(explained ratio {100 * median_explained:.0f}%). Dominant sensor: {dominant}.")
        else:
            root, confidence, explanation = self._explain()
        if explanation and mismatches:
            explanation += " " + " ".join(mismatches)

        codes, names = self.model.fault_codes, self.model.fault_names
        return {
            **{f"w_{code}": round(float(w), 3) for code, w in zip(codes, weights)},
            **{f"dbn_P_{code}": round(float(p), 3) for code, p in zip(codes, self.p_present)},
            **{f"dbn_root_{code}": round(float(p), 3) for code, p in zip(codes, self.p_root)},
            **{f"fdi_{flag}": bool(is_raised) for flag, is_raised in self.flags.items()},
            **{name: round(value, 4) for name, value in indicators.items()},
            "explained_ratio": round(explained, 3) if is_anomaly else np.nan,
            "dominant_sensor": dominant,
            "dominant_share": round(float(contributions.max()), 2),
            "early_suspicion": ", ".join(names[code] for code in self.suspected if code not in self.confirmed),
            "unknown": is_unknown,
            "mismatch": " ".join(mismatches),
            "root_cause": root,
            "root_confidence": confidence,
            "root_explanation": explanation,
            "rule_root": self.rule_result.root if self.rule_result else None,
        }

    def _update_fdi(self, t: float, measured: np.ndarray, residual: np.ndarray) -> dict[str, float]:
        value, deviation = dict(zip(SENSORS, measured)), dict(zip(SENSORS, residual))
        self.flags, indicators = self.fdi.step(t, value["temperature_C"], value["vibration_g"], value["current_A"],
                                               deviation["voltage_V"], deviation["temperature_C"])
        for flag, is_raised in self.flags.items():
            if is_raised:
                self.first_flag_time.setdefault(flag, t)
        return indicators

    def _update_unknown(self, t: float, median_explained: float) -> bool:
        """Is the recent deviation a persistent anomaly that the known signatures do not explain?"""
        is_unexplained = bool(len(self.recent_anomalies) == EFFECT_WINDOW_S
                              and np.mean(self.recent_anomalies) >= MIN_ANOMALY_SHARE
                              and median_explained < MIN_EXPLAINED_RATIO)
        self.unknown_seconds = self.unknown_seconds + 1 if is_unexplained else 0
        if self.unknown_seconds >= UNKNOWN_PERSISTENCE_S and self.unknown_since is None:
            self.unknown_since = t - UNKNOWN_PERSISTENCE_S + 1
        return is_unexplained

    def _update_cusum(self, t: float, weights: np.ndarray, is_unexplained: bool, is_judged: np.ndarray) -> None:
        mean_weights = np.mean(self.recent_weights, axis=0)
        self.cusum = np.where(is_judged, np.maximum(0.0, self.cusum + weights - self.model.cusum_drift), self.cusum)
        for i, code in enumerate(self.model.fault_codes):
            if not is_judged[i]:
                continue
            if self.cusum[i] == 0.0:
                self.cusum_zero_time[i] = t
            elif self.cusum[i] > CUSUM_LIMIT:
                onset = self.cusum_zero_time[i] + 1
                self.suspected.setdefault(code, onset)
                has_effect = mean_weights[i] >= self.model.min_confirmed_weight(mean_weights, i)
                if has_effect and not is_unexplained and code not in self.confirmed:
                    self.confirmed[code] = onset
                    self.last_rule_update = -np.inf

    def _update_rules(self, t: float) -> None:
        if self.confirmed and t - self.last_rule_update >= RULE_REFRESH_S:
            self.rule_result = self.model.resolve_chain(self.confirmed, np.array(self.weights), np.array(self.times))
            self.last_rule_update = t

    def _update_dbn(self, t: float, weights: np.ndarray) -> None:
        """Collects one DBN step of samples and filters when the next step begins."""
        step = int(t // STEP_S)
        if self.dbn_step is not None and step != self.dbn_step:
            self.belief = self.dbn.filter_step(self.belief, np.mean(self.step_weights, axis=0),
                                               np.any(self.step_flags, axis=0))
            self.p_present, self.p_root = self.dbn.summarize(self.belief)
            self.steps_present = np.where(self.p_present > DBN_ACTIVE_PROBABILITY, self.steps_present + 1, 0)
            for i, code in enumerate(self.model.fault_codes):
                if self.steps_present[i] >= DBN_ACTIVE_STEPS and code not in self.dbn_active:
                    self.dbn_active.append(code)
            self.step_weights, self.step_flags = [], []
        self.dbn_step = step
        self.step_weights.append(weights)
        self.step_flags.append([self.flags[flag] for flag in FLAGS])

    def _mismatches(self, t: float) -> list[str]:
        sustained = [flag for flag, first in self.first_flag_time.items() if t - first >= MISMATCH_PERSISTENCE_S]
        return find_mismatches(sustained, {*self.confirmed, *self.dbn_active, *self.suspected}, self.compatible)

    def _explain(self) -> tuple[int | None, str, str]:
        """Root cause, confidence and operator text. The DBN decides; the rules bridge its start-up."""
        if not self.dbn_active:
            if self.rule_result:
                return self.rule_result.root, self.rule_result.confidence, self.rule_result.explanation
            return None, "", ""
        best = int(np.argmax(self.p_root))
        root = self.model.fault_codes[best]
        if self.p_root[best] <= DBN_ROOT_PROBABILITY or root not in self.dbn_active:
            return None, "", ""
        names = self.model.fault_names
        confidence = f"P = {self.p_root[best]:.2f}"
        consequences = [f"{names[code]} (chain probability {self.dbn.chain_probability(root, code):.2f})"
                        for code in self.dbn_active if code != root]
        if consequences:
            return root, confidence, (f"Root cause: {names[root]} ({confidence}). "
                                      f"Resulting faults: {', '.join(consequences)}.")
        return root, confidence, f"Single fault: {names[root]} ({confidence})."
