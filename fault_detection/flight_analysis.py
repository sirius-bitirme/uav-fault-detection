"""
Post-flight root cause analysis of a whole flight, and statistics over many flights.

Compared with the live tracker the whole flight is available: onsets are found more accurately in
hindsight, the DBN smooths instead of filtering, and PCMCI+ examines the links between sensors.

Frozen sensors are found in the sensor data itself with the live rule (sensor_freeze.py) and left out
like in flight (sensor_mask.py), but already from their first frozen reading on. Meanwhile faults that
need the sensor keep their last weight, and their CUSUM and Granger test skip these seconds. Physical
flags keep their last state, and the sensor is no variable of the PCMCI+ graph.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from fault_detection.dataset import SENSORS, window_features
from fault_detection.dbn import any_per_step, mean_per_step, step_starts
from fault_detection.health_index import HealthIndex
from fault_detection.model_bundle import ModelBundle
from fault_detection.pcmci import causal_graph
from fault_detection.physical_fdi import (
    FLAGS,
    INDICATORS,
    replay_with_frozen_sensors,
    run_length,
    summarize_flight,
)
from fault_detection.root_cause import (
    EFFECT_WINDOW_S,
    MIN_ANOMALY_SHARE,
    MIN_EXPLAINED_RATIO,
    MISMATCH_PERSISTENCE_S,
    UNKNOWN_PERSISTENCE_S,
    ChainResult,
    confidence_labels,
    cusum_onset,
    find_mismatches,
    sensor_contributions,
)
from fault_detection.sensor_freeze import TIME_CHANNEL, SensorFreeze, frozen_rows, list_freezes
from fault_detection.sensor_mask import SensorMask

CAUSAL_GRAPH_STEP_S = 5
CAUSAL_GRAPH_LEAD_S = 60            # include some normal data before the anomaly
MIN_CAUSAL_GRAPH_SAMPLES = 40


@dataclass
class UnknownAnomaly:
    onset_s: float
    explained_ratio: float
    sensor_shares: dict[str, float]


@dataclass
class DbnResult:
    p_present: dict[int, float]
    p_root: dict[int, float]
    active: list[int]
    root: int | None                        # None if there is no clear root cause or the anomaly is unknown
    chain_probabilities: dict[int, float]   # consequence -> P(triggered by the root cause)


@dataclass
class FlightAnalysis:
    onsets: dict[int, float]                # confirmed fault -> estimated start (s)
    confirmations: dict[int, float]         # confirmed fault -> time of confirmation (s)
    suspicions: dict[int, float]            # fault -> time of the early suspicion (s)
    unknown: UnknownAnomaly | None
    sensor_onsets: dict[str, float]
    sensor_shares: dict[str, float]
    chain: ChainResult | None
    first_flags: dict[str, float]           # physical flag -> when it was first raised (s)
    fdi_summary: dict[str, float]
    confidence: dict[int, str]
    mismatches: list[str]
    dbn: DbnResult
    causal_links: list[dict]
    causal_method: str                      # empty if there was not enough anomalous data
    history: pd.DataFrame                   # per-second weights, flags and indicators
    freezes: list[SensorFreeze]
    not_judged: list[int]                   # faults that could not be judged during a freeze


def standardized_features(df: pd.DataFrame, residuals: pd.DataFrame, health_index: HealthIndex) -> pd.DataFrame:
    features = window_features(pd.concat([df[["flight_id"]], residuals], axis=1), list(residuals.columns))
    return pd.DataFrame(health_index.standardize(features.fillna(0)), index=df.index,
                        columns=features.columns)


def usable_rows(frozen: pd.DataFrame) -> np.ndarray:
    """Rows with a running clock and at least one living sensor; the others are repeated data."""
    return ~(frozen[TIME_CHANNEL] | frozen[SENSORS].all(axis=1)).values


def analyze_flight(df: pd.DataFrame, bundle: ModelBundle) -> FlightAnalysis:
    """df: one flight as returned by dataset.build_flight_frame()."""
    model, codes = bundle.root_cause, bundle.fault_codes
    frozen = frozen_rows(df)
    freezes = list_freezes(df["flight_time_s"].values, frozen)
    is_usable = usable_rows(frozen)
    df, is_lost = df[is_usable], frozen.loc[is_usable, SENSORS].values
    t = df["flight_time_s"].values
    residuals = bundle.regression.residuals(df)
    features = standardized_features(df, residuals, bundle.health_index)
    z = features.values
    weights = model.weights(z)
    contributions = sensor_contributions(z, bundle.health_index)
    is_anomaly = bundle.health_index.is_anomaly(z)
    explained = model.explained_ratio(z, weights)
    is_judged = np.ones(weights.shape, bool)
    if is_lost.any():
        z, weights, explained, is_judged = _leave_out_frozen(z, weights, explained, is_lost, bundle)
        contributions = sensor_contributions(z, bundle.health_index)
        is_anomaly = bundle.health_index.is_anomaly(z)

    is_unexplained = _unexplained_rows(is_anomaly, explained)
    unknown = _find_unknown_anomaly(t, is_unexplained, is_anomaly, explained, contributions)
    suspicions, onsets, confirmations = _find_faults(t, weights, is_unexplained, is_judged, bundle)
    shares = contributions[t >= min(onsets.values())].mean(axis=0) if onsets else np.zeros(len(SENSORS))

    # Branch 3A: physical indicators and their agreement with the signatures
    if is_lost.any():
        indicators, flags = replay_with_frozen_sensors(bundle.fdi, df, residuals, is_lost)
    else:
        indicators = bundle.fdi.indicators(df, residuals)
        flags = bundle.fdi.flags(indicators)
    first_flags = {flag: float(t[np.argmax(raised)]) for flag, raised in flags.items() if raised.any()}
    compatible = bundle.dbn.compatible_faults()
    sustained = [flag for flag, raised in flags.items() if (run_length(raised) >= MISMATCH_PERSISTENCE_S).any()]

    causal_links, causal_method = _sensor_causality(residuals, is_anomaly, is_lost)
    history = pd.DataFrame(weights, columns=[f"w_{code}" for code in codes]).assign(
        t_s=t, explained_ratio=explained.round(3), anomaly=is_anomaly,
        **{f"fdi_{flag}": flags[flag] for flag in FLAGS},
        **{name: indicators[name].values for name in INDICATORS})
    return FlightAnalysis(
        onsets=onsets, confirmations=confirmations, suspicions=suspicions, unknown=unknown,
        sensor_onsets=_sensor_onsets(t, features, is_lost), sensor_shares=dict(zip(SENSORS, shares.round(3))),
        chain=model.resolve_chain(onsets, weights, t, is_judged),
        first_flags=first_flags, fdi_summary=summarize_flight(indicators),
        confidence=confidence_labels(onsets, first_flags, compatible),
        mismatches=[] if unknown else find_mismatches(sustained, {*onsets, *suspicions}, compatible),
        dbn=_smooth_dbn(t, weights, flags, bundle, unknown is not None),
        causal_links=causal_links, causal_method=causal_method, history=history,
        freezes=freezes, not_judged=[code for code, judged in zip(codes, is_judged.all(axis=0)) if not judged])


def _leave_out_frozen(z: np.ndarray, weights: np.ndarray, explained: np.ndarray, is_lost: np.ndarray,
                      bundle: ModelBundle) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The same steps as LiveRootCause.step() with a mask. Returns z, weights, explained and is_judged."""
    z, weights, explained = z.copy(), weights.copy(), explained.copy()
    is_judged = np.ones(weights.shape, bool)
    for lost in np.unique(is_lost[is_lost.any(axis=1)], axis=0):
        mask = SensorMask(bundle, tuple(sensor for sensor, is_out in zip(SENSORS, lost) if is_out))
        for i in np.flatnonzero((is_lost == lost).all(axis=1)):
            row = z[i:i + 1]
            measured_weights = mask.weights(row)
            weights[i], is_judged[i] = measured_weights[0], mask.is_judged
            explained[i] = mask.explained_ratio(row, measured_weights)
            z[i] = mask.healthy_guess(row)[0]
    for i in range(1, len(weights)):
        weights[i] = np.where(is_judged[i], weights[i], weights[i - 1])
    return z, weights, explained, is_judged


def _unexplained_rows(is_anomaly: np.ndarray, explained: np.ndarray) -> np.ndarray:
    """Rows where most of the last seconds are anomalous and the known signatures explain little."""
    anomaly_share = pd.Series(is_anomaly.astype(float)).rolling(EFFECT_WINDOW_S).mean()
    median_explained = pd.Series(np.where(is_anomaly, explained, np.nan)).rolling(
        EFFECT_WINDOW_S, min_periods=5).median()
    return ((anomaly_share >= MIN_ANOMALY_SHARE) & (median_explained < MIN_EXPLAINED_RATIO)).values


def _find_unknown_anomaly(t: np.ndarray, is_unexplained: np.ndarray, is_anomaly: np.ndarray,
                          explained: np.ndarray, contributions: np.ndarray) -> UnknownAnomaly | None:
    is_persistent = run_length(is_unexplained) >= UNKNOWN_PERSISTENCE_S
    if not is_persistent.any():
        return None
    start = int(np.argmax(is_persistent)) - UNKNOWN_PERSISTENCE_S + 1
    region = is_unexplained.copy()
    region[:start] = False
    return UnknownAnomaly(onset_s=float(t[start]),
                          explained_ratio=float(np.nanmedian(explained[region & is_anomaly])),
                          sensor_shares=dict(zip(SENSORS, contributions[region].mean(axis=0).round(3))))


def _find_faults(t: np.ndarray, weights: np.ndarray, is_unexplained: np.ndarray, is_judged: np.ndarray,
                 bundle: ModelBundle) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """Early suspicions, onsets and confirmation times per fault code."""
    suspicions, onsets, confirmations = {}, {}, {}
    mean_weights = pd.DataFrame(weights).rolling(EFFECT_WINDOW_S, min_periods=1).mean().values
    for i, (code, drift) in enumerate(zip(bundle.fault_codes, bundle.root_cause.cusum_drift)):
        suspicion = cusum_onset(weights[:, i], drift, is_judged=is_judged[:, i])
        if suspicion:
            suspicions[code] = float(t[suspicion[0]])
        confirmation = cusum_onset(weights[:, i], drift, is_allowed=~is_unexplained, is_judged=is_judged[:, i],
                                   min_effect=bundle.root_cause.min_confirmed_weight(mean_weights, i))
        if confirmation:
            confirmations[code], onsets[code] = (float(t[index]) for index in confirmation)
    return suspicions, onsets, confirmations


def _sensor_onsets(t: np.ndarray, features: pd.DataFrame, is_lost: np.ndarray) -> dict[str, float]:
    """When every sensor started to deviate, in level or in ripple."""
    onsets = {}
    for i, sensor in enumerate(SENSORS):
        deviation = np.maximum(features[f"r_{sensor}_mean"].abs(), features[f"r_{sensor}_std"].abs()).values
        detection = cusum_onset(deviation / 3.0, drift=1.0, limit=5.0, is_judged=~is_lost[:, i])
        if detection:
            onsets[sensor] = float(t[detection[1]])
    return onsets


def _smooth_dbn(t: np.ndarray, weights: np.ndarray, flags: dict[str, np.ndarray], bundle: ModelBundle,
                is_unknown: bool) -> DbnResult:
    dbn, codes = bundle.dbn, bundle.fault_codes
    starts, counts = step_starts(t)
    flag_matrix = np.column_stack([flags[flag] for flag in FLAGS])
    final = dbn.smooth(mean_per_step(weights, starts, counts), any_per_step(flag_matrix, starts))[-1]
    p_present, p_root = dbn.summarize(final)
    active = [code for code, p in zip(codes, p_present) if p > 0.5]
    root = codes[int(np.argmax(p_root))] if active and p_root.max() > 0.5 and not is_unknown else None
    chain = {code: dbn.chain_probability(root, code) for code in active if code != root} if root else {}
    return DbnResult(p_present=dict(zip(codes, p_present.round(3))), p_root=dict(zip(codes, p_root.round(3))),
                     active=active, root=root, chain_probabilities=chain)


def _sensor_causality(residuals: pd.DataFrame, is_anomaly: np.ndarray,
                      is_lost: np.ndarray) -> tuple[list[dict], str]:
    """The graph needs gapless series, so a sensor that froze in the examined part is left out of it."""
    if not is_anomaly.any():
        return [], ""
    start = max(0, int(np.argmax(is_anomaly)) - CAUSAL_GRAPH_LEAD_S)
    is_alive = ~is_lost[start:].any(axis=0)
    increments = np.diff(residuals.values[start:, is_alive][::CAUSAL_GRAPH_STEP_S], axis=0)
    if len(increments) < MIN_CAUSAL_GRAPH_SAMPLES or is_alive.sum() < 2:
        return [], ""
    links, method = causal_graph(increments, [sensor for sensor, alive in zip(SENSORS, is_alive) if alive])
    left_out = [sensor for sensor, alive in zip(SENSORS, is_alive) if not alive]
    return links, f"{method}, without {', '.join(left_out)}" if left_out else method


def fleet_statistics(analyses: list[FlightAnalysis], bundle: ModelBundle) -> pd.DataFrame:
    """
    Statistics for every pair of faults seen together in at least one flight:
      phi          : correlation of the two faults occurring in the same flight (-1..1)
      P(2|1)       : share of the flights with fault 1 that also have fault 2
      starts_first : the fault that usually starts first
      p_sign       : sign test against "the order is random"
    """
    names, rows = bundle.fault_names, []
    onsets = [analysis.onsets for analysis in analyses]
    for i, first in enumerate(bundle.fault_codes):
        for second in bundle.fault_codes[i + 1:]:
            both = sum(first in o and second in o for o in onsets)
            only_first = sum(first in o and second not in o for o in onsets)
            only_second = sum(first not in o and second in o for o in onsets)
            neither = len(onsets) - both - only_first - only_second
            if both == 0:
                continue
            denominator = np.sqrt((both + only_first) * (only_second + neither)
                                  * (both + only_second) * (only_first + neither))
            phi = (both * neither - only_first * only_second) / denominator if denominator > 0 else np.nan
            delays = [o[second] - o[first] for o in onsets if first in o and second in o]
            first_leads = sum(delay > 0 for delay in delays)
            cause, effect = (first, second) if first_leads >= both - first_leads else (second, first)
            rows.append({
                "fault_1": names[first], "fault_2": names[second], "together": both, "phi": round(phi, 2),
                "P(2|1)": round(both / (both + only_first), 2), "P(1|2)": round(both / (both + only_second), 2),
                "starts_first": names[cause], "consistency": f"{max(first_leads, both - first_leads)}/{both}",
                "p_sign": round(binomtest(first_leads, both, 0.5).pvalue, 4),
                "mean_delay_s": round(float(np.mean(np.abs(delays))), 0),
                "learned_link": "yes" if (cause, effect) in bundle.root_cause.links else "no",
            })
    return pd.DataFrame(rows)
