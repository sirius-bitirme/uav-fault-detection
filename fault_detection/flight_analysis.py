"""
Post-flight root cause analysis of a whole flight, and statistics over many flights.

Compared with the live tracker the whole flight is available: onsets are found more accurately in
hindsight, the DBN smooths instead of filtering, and PCMCI+ examines the links between sensors.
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
from fault_detection.physical_fdi import FLAGS, INDICATORS, run_length, summarize_flight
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


def standardized_features(df: pd.DataFrame, residuals: pd.DataFrame, health_index: HealthIndex) -> pd.DataFrame:
    features = window_features(pd.concat([df[["flight_id"]], residuals], axis=1), list(residuals.columns))
    return pd.DataFrame(health_index.standardize(features.fillna(0)), index=df.index,
                        columns=features.columns)


def analyze_flight(df: pd.DataFrame, bundle: ModelBundle) -> FlightAnalysis:
    """df: one flight as returned by dataset.build_flight_frame()."""
    model, codes = bundle.root_cause, bundle.fault_codes
    t = df["flight_time_s"].values
    residuals = bundle.regression.residuals(df)
    features = standardized_features(df, residuals, bundle.health_index)
    z = features.values
    weights = model.weights(z)
    contributions = sensor_contributions(z, bundle.health_index)
    is_anomaly = bundle.health_index.is_anomaly(z)
    explained = model.explained_ratio(z, weights)

    is_unexplained = _unexplained_rows(is_anomaly, explained)
    unknown = _find_unknown_anomaly(t, is_unexplained, is_anomaly, explained, contributions)
    suspicions, onsets, confirmations = _find_faults(t, weights, is_unexplained, bundle)
    shares = contributions[t >= min(onsets.values())].mean(axis=0) if onsets else np.zeros(len(SENSORS))

    # Branch 3A: physical indicators and their agreement with the signatures
    indicators = bundle.fdi.indicators(df, residuals)
    flags = bundle.fdi.flags(indicators)
    first_flags = {flag: float(t[np.argmax(raised)]) for flag, raised in flags.items() if raised.any()}
    compatible = bundle.dbn.compatible_faults()
    sustained = [flag for flag, raised in flags.items() if (run_length(raised) >= MISMATCH_PERSISTENCE_S).any()]

    causal_links, causal_method = _sensor_causality(residuals, is_anomaly)
    history = pd.DataFrame(weights, columns=[f"w_{code}" for code in codes]).assign(
        t_s=t, explained_ratio=explained.round(3), anomaly=is_anomaly,
        **{f"fdi_{flag}": flags[flag] for flag in FLAGS},
        **{name: indicators[name].values for name in INDICATORS})
    return FlightAnalysis(
        onsets=onsets, confirmations=confirmations, suspicions=suspicions, unknown=unknown,
        sensor_onsets=_sensor_onsets(t, features), sensor_shares=dict(zip(SENSORS, shares.round(3))),
        chain=model.resolve_chain(onsets, weights, t),
        first_flags=first_flags, fdi_summary=summarize_flight(indicators),
        confidence=confidence_labels(onsets, first_flags, compatible),
        mismatches=[] if unknown else find_mismatches(sustained, {*onsets, *suspicions}, compatible),
        dbn=_smooth_dbn(t, weights, flags, bundle, unknown is not None),
        causal_links=causal_links, causal_method=causal_method, history=history)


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


def _find_faults(t: np.ndarray, weights: np.ndarray, is_unexplained: np.ndarray,
                 bundle: ModelBundle) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """Early suspicions, onsets and confirmation times per fault code."""
    suspicions, onsets, confirmations = {}, {}, {}
    mean_weights = pd.DataFrame(weights).rolling(EFFECT_WINDOW_S, min_periods=1).mean().values
    for i, (code, drift) in enumerate(zip(bundle.fault_codes, bundle.root_cause.cusum_drift)):
        suspicion = cusum_onset(weights[:, i], drift)
        if suspicion:
            suspicions[code] = float(t[suspicion[0]])
        confirmation = cusum_onset(weights[:, i], drift, is_allowed=~is_unexplained,
                                   min_effect=bundle.root_cause.min_confirmed_weight(mean_weights, i))
        if confirmation:
            confirmations[code], onsets[code] = (float(t[index]) for index in confirmation)
    return suspicions, onsets, confirmations


def _sensor_onsets(t: np.ndarray, features: pd.DataFrame) -> dict[str, float]:
    """When every sensor started to deviate, in level or in ripple."""
    onsets = {}
    for sensor in SENSORS:
        deviation = np.maximum(features[f"r_{sensor}_mean"].abs(), features[f"r_{sensor}_std"].abs()).values
        detection = cusum_onset(deviation / 3.0, drift=1.0, limit=5.0)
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


def _sensor_causality(residuals: pd.DataFrame, is_anomaly: np.ndarray) -> tuple[list[dict], str]:
    if not is_anomaly.any():
        return [], ""
    start = max(0, int(np.argmax(is_anomaly)) - CAUSAL_GRAPH_LEAD_S)
    increments = np.diff(residuals.values[start:][::CAUSAL_GRAPH_STEP_S], axis=0)
    if len(increments) < MIN_CAUSAL_GRAPH_SAMPLES:
        return [], ""
    return causal_graph(increments, SENSORS)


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
