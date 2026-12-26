"""
Step 5: exponential thermal model, when will the temperature reach its limit?

Under constant load the motor temperature approaches a final value exponentially:
    T(t) = T_inf - A * e^(-t/tau)
The curve is fitted to the last FIT_WINDOW_S seconds and the time left until the limit follows as
    dt = tau * ln[(T_inf - T_now) / (T_inf - T_LIMIT_C)]

For a fixed tau the model is linear in T_inf and A, so every candidate tau is solved with one least
squares step and the best fit wins. This is simple, fast and needs no training data.
"""

import numpy as np
import pandas as pd

T_LIMIT_C = 60.0          # highest allowed motor surface temperature; depends on the real motor
WARNING_TIME_S = 180.0    # warn when less time than this is left
FIT_WINDOW_S = 180
TIME_CONSTANT_GRID = np.geomspace(20, 2000, 60)
MIN_HEATING_C = 0.5       # smaller amplitudes are not a heating trend
MAX_FIT_ERROR_C = 1.5

NO_PREDICTION = "no prediction"
LIMIT_EXCEEDED = "limit exceeded"
BELOW_LIMIT = "stays below limit"
WARNING = "warning"
WATCH = "watch"


def fit_exponential(t: np.ndarray, temperature: np.ndarray) -> tuple[float, float, float, float, float]:
    """Best fit as (T_inf, A, tau, rms error, noise-free current temperature)."""
    t = t - t[0]
    best = None
    for tau in TIME_CONSTANT_GRID:
        design = np.column_stack([np.ones_like(t), -np.exp(-t / tau)])
        coefficients, *_ = np.linalg.lstsq(design, temperature, rcond=None)
        error = np.sqrt(np.mean((design @ coefficients - temperature) ** 2))
        if best is None or error < best[3]:
            best = (coefficients[0], coefficients[1], tau, error)
    t_inf, amplitude, tau, error = best
    current = t_inf - amplitude * np.exp(-t[-1] / tau)
    return t_inf, amplitude, tau, error, current


def time_to_limit(t: np.ndarray, temperature: np.ndarray) -> tuple[str, float]:
    """Decision and remaining seconds at the last sample."""
    if len(t) < FIT_WINDOW_S:
        return NO_PREDICTION, np.nan
    t_inf, amplitude, tau, error, current = fit_exponential(t[-FIT_WINDOW_S:], temperature[-FIT_WINDOW_S:])
    if amplitude <= MIN_HEATING_C or error > MAX_FIT_ERROR_C:
        return NO_PREDICTION, np.nan
    if current >= T_LIMIT_C:
        return LIMIT_EXCEEDED, 0.0
    if t_inf <= T_LIMIT_C:
        return BELOW_LIMIT, np.inf
    remaining = tau * np.log((t_inf - current) / (t_inf - T_LIMIT_C))
    return (WARNING if remaining < WARNING_TIME_S else WATCH), float(remaining)


def thermal_warning_rows(flight: pd.DataFrame, step_s: int = 10) -> list[int]:
    """Index labels at which a thermal warning is raised, checking every step_s seconds."""
    t = flight["flight_time_s"].values
    temperature = flight["temperature_C"].values
    return [flight.index[end - 1] for end in range(FIT_WINDOW_S, len(t) + 1, step_s)
            if time_to_limit(t[:end], temperature[:end])[0] == WARNING]
