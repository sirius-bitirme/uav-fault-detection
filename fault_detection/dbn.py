"""
Step 7: dynamic Bayesian network (DBN) for a probabilistic root cause.

The links between faults are not given to the model; it learns them from the training labels (which
fault started in which second).

Hidden state (one step = STEP_S seconds)
  Present/absent for every fault plus "the first fault of the flight". The first fault is kept as
  long as it is present, so at the end of the flight P(first fault = k | observations) is directly
  the root cause probability. Four faults give 33 states.

Transition model, learned from the labels
  P(absent -> present) = 1 - exp(-(spontaneous_k + sum of trigger_(A,k) over present A) * dt)
  Rates come from Gamma-Poisson updates, rate = (a0 + events) / (b0 + exposure). The prior is
  uninformative: every trigger rate starts near zero, so a link only appears if the data shows it.
  A link is significant if B started while A was present more often than its spontaneous rate
  explains (Poisson upper tail) and this happened in at least MIN_LINK_FLIGHTS flights.

Observation model, learned from the training data
  Signature weights: normal distributions for "present" and "absent". "Absent" is learned separately
  for the case that another fault is present, because signatures overlap and weight leaks over.
  Physical FDI flags: noisy-OR, P(flag | state) = 1 - (1 - leak) * product over present k of (1 - q_k).
  q also tells which flag is compatible with which fault.
  Consecutive steps are not independent (20 s windows), so likelihoods are tempered with
  LIKELIHOOD_EXPONENT; otherwise the network would be overconfident.

Inference
  In flight: forward filtering. After the flight: forward-backward smoothing.
"""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

from fault_detection.physical_fdi import FLAGS

STEP_S = 5
LIKELIHOOD_EXPONENT = 0.4
RECOVERY_PROBABILITY = 0.02
PRIOR_SPONTANEOUS_RATE = 1 / 3600       # 1/s
PRIOR_TRIGGER_RATE = 1e-6               # practically "no link"
SPONTANEOUS_PRIOR_STRENGTH_S = 3600.0   # prior strength, expressed as seconds of virtual data
TRIGGER_PRIOR_STRENGTH_S = 600.0
LINK_ALPHA = 0.05
MIN_LINK_FLIGHTS = 2
MIN_COMPATIBILITY = 0.1

# {"duration_s": seconds, "onsets": {fault code: start second}}
FlightRecord = dict


class DynamicBayesNet:
    def __init__(self, fault_codes: list[int]):
        self.fault_codes = list(fault_codes)
        n = len(self.fault_codes)
        # A state is (bit mask of present faults, code of the first fault).
        self.states = [(0, 0)] + [(mask, code) for mask in range(1, 2 ** n)
                                  for i, code in enumerate(self.fault_codes) if mask >> i & 1]
        self.is_present = np.array([[mask >> i & 1 for i in range(n)] for mask, _ in self.states], bool)
        self.first_fault = np.array([code for _, code in self.states])
        self.spontaneous_rate = np.full(n, PRIOR_SPONTANEOUS_RATE)
        self.trigger_rate = np.full((n, n), PRIOR_TRIGGER_RATE)
        np.fill_diagonal(self.trigger_rate, 0.0)
        self.links: dict[tuple[int, int], dict] = {}
        self._build_transition_matrix()

    # ------------------------------------------------------------ transitions
    def _build_transition_matrix(self) -> None:
        state_index = {state: i for i, state in enumerate(self.states)}
        codes = self.fault_codes
        self.transition = np.zeros((len(self.states), len(self.states)))
        for i, (_, first) in enumerate(self.states):
            before = self.is_present[i]
            rate = self.spontaneous_rate + before.astype(float) @ self.trigger_rate
            p_start = 1 - np.exp(-rate * STEP_S)
            for after in product([False, True], repeat=len(codes)):
                after = np.array(after)
                p = np.prod(np.where(before,
                                     np.where(after, 1 - RECOVERY_PROBABILITY, RECOVERY_PROBABILITY),
                                     np.where(after, p_start, 1 - p_start)))
                present = [code for code, is_on in zip(codes, after) if is_on]
                started = [code for code, was_on in zip(codes, before) if code in present and not was_on]
                if not present:
                    candidates = [0]
                elif first in present:
                    candidates = [first]
                else:
                    candidates = started or present
                mask = sum(1 << j for j, is_on in enumerate(after) if is_on)
                for candidate in candidates:
                    self.transition[i, state_index[(mask, candidate)]] += p / len(candidates)

    def learn_transitions(self, records: list[FlightRecord]) -> "DynamicBayesNet":
        """Learn both rates from labelled flights, then test which links are significant."""
        n, codes = len(self.fault_codes), self.fault_codes
        spontaneous_events, spontaneous_exposure = np.zeros(n), np.zeros(n)
        trigger_events, trigger_exposure = np.zeros((n, n)), np.zeros((n, n))
        delays: dict[tuple[int, int], list[float]] = {}
        for record in records:
            duration, onsets = float(record["duration_s"]), record["onsets"]
            for j, effect in enumerate(codes):
                effect_start = onsets.get(effect, duration)
                earlier = [c for c in onsets if c != effect and onsets[c] < effect_start]
                spontaneous_exposure[j] += effect_start
                if effect in onsets and not earlier:
                    spontaneous_events[j] += 1
                for i, cause in enumerate(codes):
                    if cause not in earlier:
                        continue
                    trigger_exposure[i, j] += effect_start - onsets[cause]
                    # The event is attributed to the most recent earlier fault.
                    if effect in onsets and cause == max(earlier, key=onsets.get):
                        trigger_events[i, j] += 1
                        delays.setdefault((cause, effect), []).append(onsets[effect] - onsets[cause])
        self.spontaneous_rate = ((PRIOR_SPONTANEOUS_RATE * SPONTANEOUS_PRIOR_STRENGTH_S + spontaneous_events)
                                 / (SPONTANEOUS_PRIOR_STRENGTH_S + spontaneous_exposure))
        self.trigger_rate = ((PRIOR_TRIGGER_RATE * TRIGGER_PRIOR_STRENGTH_S + trigger_events)
                             / (TRIGGER_PRIOR_STRENGTH_S + trigger_exposure))
        np.fill_diagonal(self.trigger_rate, 0.0)
        self.links = self._significant_links(trigger_exposure, delays)
        self._build_transition_matrix()
        return self

    def _significant_links(self, trigger_exposure: np.ndarray,
                           delays: dict[tuple[int, int], list[float]]) -> dict[tuple[int, int], dict]:
        links = {}
        for (cause, effect), observed in sorted(delays.items()):
            if len(observed) < MIN_LINK_FLIGHTS:
                continue
            i, j = self.fault_codes.index(cause), self.fault_codes.index(effect)
            # H0: while the cause is present, the effect still starts at its spontaneous rate.
            p = poisson.sf(len(observed) - 1, self.spontaneous_rate[j] * trigger_exposure[i, j])
            if p < LINK_ALPHA:
                links[(cause, effect)] = {
                    "flights": len(observed), "p": float(p),
                    "rate_ratio": float(self.trigger_rate[i, j] / self.spontaneous_rate[j]),
                    "mean_delay_s": float(np.mean(observed))}
        return links

    def chain_probability(self, cause: int, effect: int) -> float:
        """If effect started while cause was present: probability that cause triggered it."""
        i, j = self.fault_codes.index(cause), self.fault_codes.index(effect)
        return float(self.trigger_rate[i, j] / (self.trigger_rate[i, j] + self.spontaneous_rate[j]))

    # ------------------------------------------------------------ observations
    def fit_observations(self, weights: np.ndarray, flags: np.ndarray, labels: np.ndarray) -> "DynamicBayesNet":
        """
        weights: (steps, faults) mean signature weights, flags: (steps, 4) FDI flags,
        labels: (steps, faults) which faults were really present.
        """
        n = len(self.fault_codes)
        self.present_mean, self.present_std = np.zeros(n), np.zeros(n)
        self.absent_mean, self.absent_std = np.zeros(n), np.zeros(n)
        self.leak_mean, self.leak_std = np.zeros(n), np.zeros(n)     # absent, but another one is present
        for i in range(n):
            is_present = labels[:, i]
            is_other_present = np.delete(labels, i, axis=1).any(axis=1)
            present = weights[is_present, i]
            absent = weights[~is_present & ~is_other_present, i]
            leaked = weights[~is_present & is_other_present, i]
            self.present_mean[i], self.present_std[i] = present.mean(), max(present.std(), 0.1)
            self.absent_mean[i], self.absent_std[i] = absent.mean(), max(absent.std(), 0.03)
            if len(leaked) > 10:
                self.leak_mean[i], self.leak_std[i] = leaked.mean(), max(leaked.std() * 2, 0.08)
            else:
                self.leak_mean[i], self.leak_std[i] = self.absent_mean[i], 0.08
        self.false_flag_rate = np.clip(flags[~labels.any(axis=1)].mean(axis=0), 1e-3, 0.5)
        self.flag_probability = np.zeros((n, len(FLAGS)))
        for i in range(n):
            is_only_fault = labels[:, i] & (labels.sum(axis=1) == 1)
            if is_only_fault.any():
                frequency = flags[is_only_fault].mean(axis=0)
                self.flag_probability[i] = np.clip(
                    (frequency - self.false_flag_rate) / (1 - self.false_flag_rate), 1e-3, 0.99)
        return self

    def compatible_faults(self) -> dict[str, set[int]]:
        """Learned compatibility: FDI flag -> faults that raise it."""
        return {flag: {code for i, code in enumerate(self.fault_codes)
                       if self.flag_probability[i, j] >= MIN_COMPATIBILITY}
                for j, flag in enumerate(FLAGS)}

    def log_likelihood(self, weights: np.ndarray, flags: np.ndarray) -> np.ndarray:
        """Tempered observation log-likelihood of one step for every state."""
        is_present = self.is_present
        is_other_present = (is_present.sum(axis=1, keepdims=True) - is_present) > 0
        weight_term = np.where(
            is_present, norm.logpdf(weights, self.present_mean, self.present_std),
            np.where(is_other_present, norm.logpdf(weights, self.leak_mean, self.leak_std),
                     norm.logpdf(weights, self.absent_mean, self.absent_std))).sum(axis=1)
        p_silent = np.prod(np.where(is_present[:, :, None], 1 - self.flag_probability[None], 1.0), axis=1)
        p_flag = 1 - (1 - self.false_flag_rate) * p_silent
        flag_term = np.where(np.asarray(flags, bool), np.log(p_flag), np.log1p(-p_flag)).sum(axis=1)
        return LIKELIHOOD_EXPONENT * (weight_term + flag_term)

    # ------------------------------------------------------------ inference
    def initial_belief(self) -> np.ndarray:
        """Every flight starts without a fault."""
        belief = np.zeros(len(self.states))
        belief[0] = 1.0
        return belief

    def filter_step(self, belief: np.ndarray, weights: np.ndarray, flags: np.ndarray) -> np.ndarray:
        """P(state | observations so far) after one more step."""
        log_likelihood = self.log_likelihood(weights, flags)
        belief = (belief @ self.transition) * np.exp(log_likelihood - log_likelihood.max())
        return belief / belief.sum()

    def smooth(self, weights: np.ndarray, flags: np.ndarray) -> np.ndarray:
        """P(state | all observations of the flight) for every step."""
        belief, filtered = self.initial_belief(), []
        for step_weights, step_flags in zip(weights, flags):
            belief = self.filter_step(belief, step_weights, step_flags)
            filtered.append(belief)
        filtered = np.array(filtered)

        smoothed = np.zeros_like(filtered)
        smoothed[-1] = filtered[-1]
        backward = np.ones(len(self.states))
        for step in range(len(filtered) - 2, -1, -1):
            log_likelihood = self.log_likelihood(weights[step + 1], flags[step + 1])
            backward = self.transition @ (np.exp(log_likelihood - log_likelihood.max()) * backward)
            backward /= backward.sum()
            posterior = filtered[step] * backward
            smoothed[step] = posterior / posterior.sum()
        return smoothed

    def summarize(self, belief: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """P(fault present) and P(root cause = fault), both in the order of fault_codes."""
        p_root = np.array([belief[self.first_fault == code].sum() for code in self.fault_codes])
        return belief @ self.is_present, p_root


def step_starts(time_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First row index and row count of every STEP_S step."""
    _, starts, counts = np.unique((np.asarray(time_s) // STEP_S).astype(int),
                                  return_index=True, return_counts=True)
    return starts, counts


def mean_per_step(values: np.ndarray, starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return np.add.reduceat(values, starts, axis=0) / counts[:, None]


def any_per_step(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return np.maximum.reduceat(values.astype(int), starts, axis=0).astype(bool)


def records_from_labels(df: pd.DataFrame, fault_codes: list[int]) -> list[FlightRecord]:
    """Fault start times of every labelled flight, the input of learn_transitions()."""
    records = []
    for _, flight in df.groupby("flight_id"):
        t = flight["flight_time_s"].values
        onsets = {}
        for code in fault_codes:
            is_present = flight[f"fault_{code}"].values.astype(bool)
            if is_present.any():
                onsets[code] = float(t[np.argmax(is_present)])
        records.append({"duration_s": float(t[-1] - t[0] + 1), "onsets": onsets})
    return records
