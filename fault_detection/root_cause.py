"""
Step 7: statistical root cause analysis (shared model and statistics).

Question: which sensor does the anomaly come from, which faults are active, and if there are
several, which one is the root cause and which ones are its consequences?

Why not simply use the Random Forest output? When two faults overlap, the sensor pattern is a
mixture that a classifier easily misses or confuses with another fault. The root cause analysis
therefore works directly on the residuals:

1. Mahalanobis contributions share D^2 among the sensors ("70% of the anomaly is temperature").
   No fault labels are needed, so this also works for unknown faults.
2. Signature decomposition (non-negative least squares). Every fault has a signature, its mean
   standardized residual vector. The current residual is written as z ~ w1*S1 + w2*S2 + ..., w >= 0.
   w_k is the severity of fault k (1 = the most severe level in training). Fault effects are
   roughly additive, so mixtures that never occurred in training are separated as well.
3. CUSUM change point (Page test) + effect size. S_t = max(0, S_(t-1) + w_t - drift); the deviation
   is significant once S exceeds a limit, and it started when S was last zero. This estimates when
   the deviation began rather than when a threshold was crossed, which gives the order of the
   faults. Signatures overlap, so a growing fault leaks some weight to its neighbours; a fault only
   counts if its mean weight is also large enough in absolute terms and relative to the others.
4. Granger test: does the past of A explain the rise of B better than B's own past does? Unlike
   correlation it has a direction, but it shows predictive, not true causality.
5. Explained ratio, R^2 = 1 - |z - S*w|^2 / |z|^2. An anomaly with a low R^2 resembles no known
   fault, so it is reported as unknown instead of being given a wrong name.

Two decision levels make slow degradation visible early:
   Early suspicion : CUSUM is significant, the effect is still small. Information only, no alarm.
   Confirmed fault : CUSUM is significant, the effect is large and the signatures explain it.

The same model is used in flight (live_root_cause.py) and after it (flight_analysis.py).
"""

from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import f as f_distribution

from fault_detection.dataset import SENSORS
from fault_detection.health_index import HealthIndex
from fault_detection.physical_fdi import FLAG_NAMES

CUSUM_DRIFT = 0.03          # weights below this count as noise; see RootCauseModel.cusum_drift
CUSUM_LIMIT = 1.0           # accumulated deviation that is significant
MIN_EFFECT_WEIGHT = 0.25    # mean weight a confirmed fault must reach
EFFECT_WINDOW_S = 30
MIN_EXPLAINED_RATIO = 0.6   # below this the known faults do not explain the deviation
MIN_ANOMALY_SHARE = 0.8     # share of the effect window that must be anomalous
UNKNOWN_PERSISTENCE_S = 10
MISMATCH_PERSISTENCE_S = 60  # FDI often reacts before the signatures do; wait before reporting

MIN_PRECEDENCE_S = 15       # onsets closer than this have no clear order
GRANGER_STEP_S = 5          # rows are correlated through the 20 s window, so sample every 5 s
GRANGER_LAGS = 3
SIGNIFICANCE = 0.05

SIGNATURE_ROWS = 60         # a signature is the end of the single-fault phase, where it is strongest


@dataclass
class ChainLink:
    """Evidence for "cause triggered effect" between two active faults."""
    cause: int
    effect: int
    delay_s: float
    correlation: float
    granger_p_forward: float
    granger_p_backward: float
    learned_link: dict | None     # statistics learned by the DBN, None if never observed

    @property
    def has_precedence(self) -> bool:
        return self.delay_s >= MIN_PRECEDENCE_S

    @property
    def has_granger_direction(self) -> bool:
        return self.granger_p_forward < SIGNIFICANCE and not self.granger_p_backward < SIGNIFICANCE

    @property
    def score(self) -> int:
        """Number of supporting pieces of evidence, 0 to 3."""
        return int(self.has_precedence) + int(self.has_granger_direction) + int(self.learned_link is not None)

    @property
    def confidence(self) -> str:
        return {3: "high", 2: "medium"}.get(self.score, "low")


@dataclass
class ChainResult:
    """Rule-based root cause decision; the texts are shown to the operator."""
    root: int | None
    confidence: str
    explanation: str
    links: list[ChainLink] = field(default_factory=list)


# ---------------------------------------------------------------- statistics
def sensor_contributions(standardized: np.ndarray, health_index: HealthIndex) -> np.ndarray:
    """Share of every sensor in the Mahalanobis distance; each row sums to 1."""
    difference = standardized - health_index.covariance.location_
    contribution = difference * (difference @ health_index.covariance.precision_)
    feature_names = health_index.scaler.feature_names_in_
    per_sensor = np.column_stack([
        sum(contribution[:, i] for i, name in enumerate(feature_names) if name.startswith(f"r_{sensor}"))
        for sensor in SENSORS])
    per_sensor = np.clip(per_sensor, 0, None)
    total = per_sensor.sum(axis=1, keepdims=True)
    return np.divide(per_sensor, total, out=np.zeros_like(per_sensor), where=total > 0)


def longest_run(flags: np.ndarray) -> slice:
    """The longest uninterrupted stretch of True values (lags need gapless samples)."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2)
    return slice(*max(edges, key=lambda edge: edge[1] - edge[0])) if len(edges) else slice(0, 0)


def granger_p_value(cause: np.ndarray, effect: np.ndarray) -> float:
    """
    F-test: does the past level of cause help to explain the increments of effect?
      Restricted: dy_t = c + b1*t + b2*t^2 + sum a_i * dy_(t-i)
      Full      : the same + sum g_i * x_(t-i)
    The t and t^2 terms absorb a common time trend; without them any two rising series would seem
    to explain each other.
    """
    lags = GRANGER_LAGS
    x = np.asarray(cause, float)[::GRANGER_STEP_S]
    dy = np.diff(np.asarray(effect, float)[::GRANGER_STEP_S])
    n = len(dy) - lags
    if n < 3 * lags + 6 or np.allclose(dy, 0):
        return np.nan
    t = np.arange(n) / n
    target = dy[lags:]
    restricted = np.column_stack([np.ones(n), t, t ** 2] + [dy[lags - i:-i] for i in range(1, lags + 1)])
    full = np.column_stack([restricted] + [x[lags - i + 1:len(x) - i] for i in range(1, lags + 1)])

    def residual_sum_of_squares(design: np.ndarray) -> float:
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        return float(((target - design @ coefficients) ** 2).sum())

    rss_restricted, rss_full = residual_sum_of_squares(restricted), residual_sum_of_squares(full)
    degrees = n - full.shape[1]
    if rss_full <= 0 or degrees <= 0:
        return np.nan
    f_value = ((rss_restricted - rss_full) / lags) / (rss_full / degrees)
    return float(f_distribution.sf(f_value, lags, degrees))


def cusum_onset(series: np.ndarray, drift: float = CUSUM_DRIFT, limit: float = CUSUM_LIMIT,
                min_effect: np.ndarray | None = None,
                is_allowed: np.ndarray | None = None,
                is_judged: np.ndarray | None = None) -> tuple[int, int] | None:
    """
    Page CUSUM: (index of detection, index of onset), or None if there is no deviation.

    min_effect: per-sample limit that the mean of the last EFFECT_WINDOW_S samples must also reach.
    is_allowed: per-sample mask of where a detection may happen.
    is_judged: samples outside this mask (frozen sensor) are skipped and the sum waits.
    Without either of the first two conditions the result is the "early suspicion".
    """
    effect = pd.Series(series).rolling(EFFECT_WINDOW_S, min_periods=1).mean().values
    can_detect = np.ones(len(series), bool)
    if min_effect is not None:
        can_detect &= effect >= min_effect
    if is_allowed is not None:
        can_detect &= is_allowed
    total, last_zero = 0.0, 0
    for i, value in enumerate(series):
        if is_judged is not None and not is_judged[i]:
            continue
        total = max(0.0, total + value - drift)
        if total == 0.0:
            last_zero = i
        elif total > limit and can_detect[i]:
            return i, last_zero + 1
    return None


# ---------------------------------------------------------------- agreement of the two branches
def confidence_labels(confirmed: Collection[int], raised_flags: Collection[str],
                      compatible: dict[str, set[int]]) -> dict[int, str]:
    """Confidence label for every confirmed fault: do the physical flags support the signature?"""
    labels = {}
    for code in confirmed:
        support = [flag for flag in raised_flags if code in compatible[flag]]
        labels[code] = (f"confirmed, high confidence (physical indicator: {', '.join(support)})" if support
                        else "signature based, medium confidence (no physical indicator)")
    return labels


def find_mismatches(sustained_flags: Collection[str], faults_with_trace: Collection[int],
                    compatible: dict[str, set[int]]) -> list[str]:
    """Physical flags for which no compatible fault left any trace in the signatures."""
    return [f"Model mismatch: {FLAG_NAMES[flag]}, but no compatible fault signature "
            f"(possibly a missing signature or sensor calibration drift)"
            for flag in sustained_flags
            if compatible[flag] and not compatible[flag] & set(faults_with_trace)]


# ---------------------------------------------------------------- model
class RootCauseModel:
    def __init__(self, fault_names: dict[int, str]):
        self.fault_names = dict(fault_names)
        self.fault_codes = list(fault_names)
        # Significant links learned by the DBN: (cause, effect) -> statistics. Set by train.py.
        self.links: dict[tuple[int, int], dict] = {}

    def fit(self, features: pd.DataFrame, labels: np.ndarray, flight_ids: np.ndarray) -> "RootCauseModel":
        """
        features: standardized residual features, labels: boolean (rows, faults) matrix.
        Only rows with a single fault are used for the signatures (in chained flights the part
        before the second fault), so two signatures never mix.
        """
        signatures = {}
        for i, code in enumerate(self.fault_codes):
            is_only_fault = labels[:, i] & (labels.sum(axis=1) == 1)
            is_selected = np.zeros(len(labels), bool)
            for flight_id in np.unique(flight_ids[is_only_fault]):
                rows = np.where(is_only_fault & (flight_ids == flight_id))[0]
                is_selected[rows[-SIGNATURE_ROWS:]] = True
            signatures[code] = features[is_selected].mean()
        self.signatures = pd.DataFrame(signatures).values        # (features, faults)

        # Leakage: weight of an absent fault relative to the largest present one.
        leakage = []
        for weights, is_present in zip(self.weights(features.values[::3]), labels[::3]):
            if is_present.any() and not is_present.all() and weights[is_present].max() > 0.5:
                leakage.append(weights[~is_present].max() / weights[is_present].max())
        self.leakage_ratio = float(np.percentile(leakage, 99)) if leakage else 0.0
        healthy = features[~labels.any(axis=1)].values[::5]
        self.healthy_weight_noise = np.percentile(self.weights(healthy), 99.5, axis=0)
        return self

    @property
    def cusum_drift(self) -> np.ndarray:
        """CUSUM drift of every fault: at least its weight noise in healthy data."""
        return np.maximum(CUSUM_DRIFT, self.healthy_weight_noise)

    def weights(self, standardized: np.ndarray) -> np.ndarray:
        """Severity of every fault, shape (rows, faults)."""
        return np.array([nnls(self.signatures, row)[0] for row in standardized])

    def explained_ratio(self, standardized: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """R^2 per row: how much of the deviation the known signatures explain."""
        unexplained = ((standardized - weights @ self.signatures.T) ** 2).sum(axis=1)
        return 1 - unexplained / np.maximum((standardized ** 2).sum(axis=1), 1e-9)

    def min_confirmed_weight(self, mean_weights: np.ndarray, fault_index: int) -> np.ndarray:
        """Weight a fault must reach to be more than leakage from the strongest other fault."""
        others = np.delete(mean_weights, fault_index, axis=-1)
        strongest_other = others.max(axis=-1) if others.shape[-1] else 0.0
        return np.maximum(MIN_EFFECT_WEIGHT, self.leakage_ratio * strongest_other)

    def resolve_chain(self, onsets: dict[int, float], weights: np.ndarray, t: np.ndarray,
                      is_judged: np.ndarray | None = None) -> ChainResult | None:
        """
        Rule-based root cause from the onset times of the confirmed faults and the weight history.
        The earliest fault is the root cause if at least two pieces of evidence link it to another.
        is_judged: (rows, faults), False where a frozen sensor hides the fault; those weights are no evidence.
        """
        active = sorted(onsets, key=onsets.get)
        if not active:
            return None
        root = active[0]
        if len(active) == 1:
            return ChainResult(root, "single fault", f"Single fault: {self.fault_names[root]}")

        start = max(0, np.searchsorted(t, onsets[root] - 30))
        is_judged = None if is_judged is None else is_judged[start:]
        links = [self._examine_link(cause, effect, onsets, weights[start:], is_judged)
                 for i, cause in enumerate(active) for effect in active[i + 1:]]
        consequences = [link.effect for link in links if link.cause == root and link.score >= 2]
        if not consequences:
            return ChainResult(None, "low", f"{len(active)} faults are active, but no reliable chain was found between "
                               "them. They may be independent faults or have a common external cause.", links)
        names = ", ".join(self.fault_names[code] for code in consequences)
        strongest = max(links, key=lambda link: link.score)
        return ChainResult(root, strongest.confidence,
                           f"Root cause: {self.fault_names[root]}. Resulting faults: {names}.", links)

    def _examine_link(self, cause: int, effect: int, onsets: dict[int, float], weights: np.ndarray,
                      is_judged: np.ndarray | None) -> ChainLink:
        pair = [self.fault_codes.index(cause), self.fault_codes.index(effect)]
        if is_judged is not None:
            weights = weights[longest_run(is_judged[:, pair].all(axis=1))]
        cause_weights, effect_weights = weights[:, pair].T
        is_varying = len(weights) > 0 and cause_weights.std() > 0 and effect_weights.std() > 0
        return ChainLink(
            cause, effect, delay_s=onsets[effect] - onsets[cause],
            correlation=float(np.corrcoef(cause_weights, effect_weights)[0, 1]) if is_varying else np.nan,
            granger_p_forward=granger_p_value(cause_weights, effect_weights),
            granger_p_backward=granger_p_value(effect_weights, cause_weights),
            learned_link=self.links.get((cause, effect)))
