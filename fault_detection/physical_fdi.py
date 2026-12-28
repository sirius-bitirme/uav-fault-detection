"""
Step 7, branch 3A: physical fault detection and isolation (FDI).

The signature branch (root_cause.py) asks "which learned fault signature does this residual look
like?". This branch instead computes four indicators with physical units, giving a second and
independent piece of evidence. Agreement raises confidence; disagreement hints at a missing
signature or a sensor problem.

Indicators
- dR_ohm            Equivalent internal resistance rise, -(V_measured - V_expected) / I. A battery with
                    higher internal resistance drops more voltage at the same current.
- dT_inf_C          Equilibrium temperature T_inf of the exponential fit, relative to healthy flights.
                    Worse cooling or higher losses raise it.
- ripple_ratio      Current ripple relative to healthy flights, chi-square variance test:
                    (n-1) * s^2 / sigma0^2 ~ chi2(n-1). Unbalanced phases cause torque ripple.
- vibration_ratio   Mean vibration relative to healthy flights. An unbalanced propeller raises it.

A flag needs statistical significance AND a physically relevant effect size (a 1 mOhm rise can be
significant yet irrelevant), sustained for PERSISTENCE_S seconds.

Indicators do not map one-to-one to faults: phase asymmetry also heats the motor, for example. The
flags (R, T, V, D) therefore never name a fault; which flag fits which fault is learned by the DBN.

Trend across flights
Every flight leaves a summary of its indicators. A monotonic rise over the last flights is tested
with Mann-Kendall (non-parametric, robust to outliers) and its slope is estimated with Sen's method.
This catches degradation that is too slow to be visible within one flight, such as battery ageing.
"""

from collections import deque

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from fault_detection.dataset import SENSORS
from fault_detection.thermal import FIT_WINDOW_S, MAX_FIT_ERROR_C, T_LIMIT_C, fit_exponential

FLAGS = ["R", "T", "V", "D"]          # resistance, thermal, vibration, current ripple
FLAG_NAMES = {"R": "equivalent internal resistance rise", "T": "high equilibrium temperature",
              "V": "high vibration", "D": "high current ripple"}
INDICATORS = ["dR_ohm", "dT_inf_C", "ripple_ratio", "vibration_ratio"]

RESIDUAL_WINDOW_S = 30
RIPPLE_WINDOW_S = 20
MIN_SAMPLES = 10
THERMAL_FIT_INTERVAL_S = 10
PERSISTENCE_S = 10
MAX_EQUILIBRIUM_C = 150.0
SUMMARY_WINDOW_S = 120

# Physical effect sizes: engineering decisions that must be tuned to the real hardware.
MIN_RESISTANCE_RISE_OHM = 0.01        # thermal stress alone can reach about 0.007
MIN_OBSERVED_HEATING_C = 2.0          # the motor must really be warmer; extrapolation is not enough
MIN_EQUILIBRIUM_RISE_C = 5.0
MIN_RIPPLE_RATIO = 1.3
MIN_VIBRATION_RATIO = 1.25
# Statistical significance: strict, because the tests run every second.
MIN_Z_SCORE = 5.0
MIN_THERMAL_Z_SCORE = 3
MAX_P_VALUE = 1e-3

# Values regarded as critical when extrapolating the trend across flights.
TREND_LIMITS = {"dR_ohm": 0.03, "T_inf_C": T_LIMIT_C, "ripple_ratio": 2.0, "vibration_ratio": 2.0}
TREND_WINDOW_FLIGHTS = 12
# With 4-5 flights even randomly ordered values can reach p < 0.05.
MIN_TREND_FLIGHTS = 6


def run_length(flags: np.ndarray) -> np.ndarray:
    """For every element, how many consecutive True values end there."""
    flags = pd.Series(np.asarray(flags, bool))
    return flags.groupby((~flags).cumsum()).cumsum().values


def _equilibrium_temperature(t: np.ndarray, temperature: np.ndarray) -> float:
    t_inf, _, _, error, _ = fit_exponential(t, temperature)
    return min(t_inf, MAX_EQUILIBRIUM_C) if (error < MAX_FIT_ERROR_C and np.isfinite(t_inf)) else np.nan


class PhysicalFDI:
    def fit(self, healthy_flights: pd.DataFrame, residuals: pd.DataFrame) -> "PhysicalFDI":
        """Baselines from completely healthy flights and their out-of-fold residuals."""
        measured = self._measure(healthy_flights, residuals)
        self.resistance_mean = float(measured["dR_ohm"].mean())
        self.resistance_std = float(measured["dR_ohm"].std())
        self.current_std = float(measured["_current_std"].median())
        self.vibration_mean = float(healthy_flights["vibration_g"].mean())
        self.vibration_std = float(healthy_flights["vibration_g"].std())
        final = measured.groupby(healthy_flights["flight_id"])["_t_inf"].last().dropna()
        self.equilibrium_mean = float(final.median())
        self.equilibrium_std = float(final.std())
        return self

    @staticmethod
    def _measure(df: pd.DataFrame, residuals: pd.DataFrame) -> pd.DataFrame:
        """Windowed quantities that do not depend on the baselines; windows only look back."""
        flight_id = df["flight_id"]

        def rolling_by_flight(values: pd.Series, window: int):
            return values.groupby(flight_id).rolling(window, min_periods=MIN_SAMPLES)

        def flat(result: pd.Series) -> pd.Series:
            return result.reset_index(level=0, drop=True)

        resistance = -residuals["r_voltage_V"] / np.maximum(df["current_A"], 1.0)
        out = pd.DataFrame(index=df.index)
        out["_heating"] = flat(rolling_by_flight(residuals["r_temperature_C"], RESIDUAL_WINDOW_S).mean())
        out["dR_ohm"] = flat(rolling_by_flight(resistance, RESIDUAL_WINDOW_S).mean())
        out["_current_std"] = flat(rolling_by_flight(df["current_A"], RIPPLE_WINDOW_S).std())
        out["_vibration"] = flat(rolling_by_flight(df["vibration_g"], RIPPLE_WINDOW_S).mean())

        t_inf = pd.Series(np.nan, index=df.index)
        for _, flight in df.groupby(flight_id):
            t, temperature = flight["flight_time_s"].values, flight["temperature_C"].values
            latest = np.full(len(flight), np.nan)
            for end in range(FIT_WINDOW_S, len(flight) + 1, THERMAL_FIT_INTERVAL_S):
                window = slice(end - FIT_WINDOW_S, end)
                # The value stays valid until the next fit.
                latest[end - 1:] = _equilibrium_temperature(t[window], temperature[window])
            t_inf.loc[flight.index] = latest
        out["_t_inf"] = t_inf
        return out

    def indicators(self, df: pd.DataFrame, residuals: pd.DataFrame) -> pd.DataFrame:
        """All indicators for every row (plus the underscore columns needed by flags())."""
        out = self._measure(df, residuals)
        out["dT_inf_C"] = out["_t_inf"] - self.equilibrium_mean
        out["ripple_ratio"] = out["_current_std"] / self.current_std
        out["vibration_ratio"] = out["_vibration"] / self.vibration_mean
        return out

    def exceeded(self, resistance_rise, heating, current_std, vibration, t_inf) -> dict:
        """
        Which indicators exceed their limits right now, before the persistence rule. Works for
        scalars (live) and for whole columns (post-flight); undefined (NaN) values never exceed.
        """
        n = RIPPLE_WINDOW_S
        resistance_z = (resistance_rise - self.resistance_mean) / max(self.resistance_std, 1e-6)
        ripple_p = chi2.sf((n - 1) * current_std ** 2 / self.current_std ** 2, n - 1)
        vibration_z = (vibration - self.vibration_mean) / (self.vibration_std / np.sqrt(n))
        equilibrium_rise = t_inf - self.equilibrium_mean
        equilibrium_z = equilibrium_rise / max(self.equilibrium_std, 0.5)
        return {
            "R": (resistance_z > MIN_Z_SCORE) & (resistance_rise > MIN_RESISTANCE_RISE_OHM),
            "T": ((equilibrium_z > MIN_THERMAL_Z_SCORE) & (equilibrium_rise > MIN_EQUILIBRIUM_RISE_C)
                  & (heating > MIN_OBSERVED_HEATING_C)),
            "V": (vibration_z > MIN_Z_SCORE) & (vibration / self.vibration_mean > MIN_VIBRATION_RATIO),
            "D": (ripple_p < MAX_P_VALUE) & (current_std / self.current_std > MIN_RIPPLE_RATIO),
        }

    def flags(self, indicators: pd.DataFrame) -> dict[str, np.ndarray]:
        """Persistent flags for every row of a single flight or of consecutive flights."""
        exceeded = self.exceeded(indicators["dR_ohm"], indicators["_heating"], indicators["_current_std"],
                                 indicators["_vibration"], indicators["_t_inf"])
        return {flag: run_length(values) >= PERSISTENCE_S for flag, values in exceeded.items()}


class LivePhysicalFDI:
    """Computes the same indicators and flags one second at a time, keeping the history in queues."""

    def __init__(self, fdi: PhysicalFDI):
        self.fdi = fdi
        self.resistance = deque(maxlen=RESIDUAL_WINDOW_S)
        self.heating = deque(maxlen=RESIDUAL_WINDOW_S)
        self.current = deque(maxlen=RIPPLE_WINDOW_S)
        self.vibration = deque(maxlen=RIPPLE_WINDOW_S)
        self.time = deque(maxlen=FIT_WINDOW_S)
        self.temperature = deque(maxlen=FIT_WINDOW_S)
        self.t_inf = np.nan
        self.seconds_exceeded = dict.fromkeys(FLAGS, 0)
        self.n_samples = 0

    def step(self, t: float, temperature: float, vibration: float, current: float,
             voltage_residual: float, temperature_residual: float) -> tuple[dict[str, bool], dict[str, float]]:
        """
        Returns the persistent flags and the indicator values. The value of a frozen sensor is NaN;
        indicators that need it are then undefined and their flags keep the last known state.
        """
        self.n_samples += 1
        self.resistance.append(-voltage_residual / max(current, 1.0))
        self.heating.append(temperature_residual)
        self.current.append(current)
        self.vibration.append(vibration)
        if np.isfinite(temperature):
            self.time.append(t)
            self.temperature.append(temperature)
        if self.n_samples >= FIT_WINDOW_S and self.n_samples % THERMAL_FIT_INTERVAL_S == 0:
            self.t_inf = _equilibrium_temperature(np.array(self.time), np.array(self.temperature))
        if self.n_samples < MIN_SAMPLES:
            return dict.fromkeys(FLAGS, False), {}

        resistance_rise = float(np.mean(self.resistance))
        current_std = float(np.std(self.current, ddof=1))
        vibration_mean = float(np.mean(self.vibration))
        exceeded = self.fdi.exceeded(resistance_rise, float(np.mean(self.heating)), current_std,
                                     vibration_mean, self.t_inf)
        needed = {"R": resistance_rise, "T": np.mean(self.heating), "V": vibration_mean, "D": current_std}
        for flag in FLAGS:
            if np.isnan(needed[flag]):
                continue
            self.seconds_exceeded[flag] = self.seconds_exceeded[flag] + 1 if exceeded[flag] else 0
        indicators = {"dR_ohm": resistance_rise, "dT_inf_C": self.t_inf - self.fdi.equilibrium_mean,
                      "ripple_ratio": current_std / self.fdi.current_std,
                      "vibration_ratio": vibration_mean / self.fdi.vibration_mean}
        return {flag: self.seconds_exceeded[flag] >= PERSISTENCE_S for flag in FLAGS}, indicators


def replay_with_frozen_sensors(fdi: PhysicalFDI, df: pd.DataFrame, residuals: pd.DataFrame,
                               is_lost: np.ndarray) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Indicators and flags of one recorded flight without the frozen values, second by second like in
    flight. is_lost: (rows, sensors) in the order of SENSORS.
    """
    live, rows, flags = LivePhysicalFDI(fdi), [], []
    measured = df[SENSORS].mask(is_lost)
    deviation = residuals[["r_voltage_V", "r_temperature_C"]].mask(
        is_lost[:, [SENSORS.index("voltage_V"), SENSORS.index("temperature_C")]])
    for t, temperature, vibration, current, voltage_residual, temperature_residual in zip(
            df["flight_time_s"].values, measured["temperature_C"].values, measured["vibration_g"].values,
            measured["current_A"].values, *deviation.values.T):
        raised, indicators = live.step(t, temperature, vibration, current, voltage_residual, temperature_residual)
        rows.append({**indicators, "_t_inf": live.t_inf})
        flags.append([raised[flag] for flag in FLAGS])
    return (pd.DataFrame(rows, index=df.index, columns=[*INDICATORS, "_t_inf"]),
            dict(zip(FLAGS, np.array(flags).T)))


# ---------------------------------------------------------------- trend across flights
def summarize_flight(indicators: pd.DataFrame) -> dict[str, float]:
    """Indicator summary over the end of one flight, the input of the trend analysis."""
    final = indicators.iloc[-SUMMARY_WINDOW_S:]
    t_inf = indicators["_t_inf"].dropna()
    return {"dR_ohm": float(final["dR_ohm"].median()),
            "T_inf_C": float(t_inf.iloc[-1]) if len(t_inf) else np.nan,
            "ripple_ratio": float(final["ripple_ratio"].median()),
            "vibration_ratio": float(final["vibration_ratio"].median())}


def mann_kendall(x: np.ndarray) -> tuple[float, float]:
    """Mann-Kendall trend test: (z, one-sided p-value for an increase)."""
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n))
    _, ties = np.unique(x, return_counts=True)
    variance = (n * (n - 1) * (2 * n + 5) - sum(c * (c - 1) * (2 * c + 5) for c in ties)) / 18
    z = (s - np.sign(s)) / np.sqrt(variance) if variance > 0 else 0.0
    return float(z), float(norm.sf(z))


def sen_slope(x: np.ndarray) -> float:
    """Median slope over all pairs of points, i.e. the change per flight."""
    i, j = np.triu_indices(len(x), 1)
    return float(np.median((x[j] - x[i]) / (j - i)))


def analyze_trend(history: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """
    history: flight summaries in flight order. For every indicator: is it rising, how fast, and how
    many flights are left until its limit. Empty if there are fewer than MIN_TREND_FLIGHTS flights.
    """
    rows = []
    recent = history.tail(TREND_WINDOW_FLIGHTS)
    for indicator, limit in TREND_LIMITS.items():
        x = recent[indicator].values.astype(float)
        x = x[np.isfinite(x)]
        if len(x) < MIN_TREND_FLIGHTS:
            continue
        z, p = mann_kendall(x)
        slope, latest = sen_slope(x), float(x[-1])
        if latest >= limit:
            flights_left = 0
        else:
            flights_left = (limit - latest) / slope if slope > 0 else np.inf
        rows.append({"indicator": indicator, "n_flights": len(x), "mk_z": round(z, 2), "p": round(p, 4),
                     "is_rising": bool(p < alpha and slope > 0), "slope_per_flight": slope,
                     "latest_value": latest, "limit": limit, "flights_to_limit": flights_left})
    return pd.DataFrame(rows)
