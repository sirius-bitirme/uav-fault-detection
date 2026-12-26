"""
Step 1: healthy-behaviour regression, r = x - f(c).

Learns what every sensor should read in a healthy flight under the given conditions. Subtracting
that expectation from the measurement leaves only the unexpected part, the residual.

Conditions (c):
- flight_time_s        : discharge and heating depend on it (constant throttle)
- initial_temperature_C : stands in for the ambient temperature
- initial_voltage_V  : stands in for the initial battery charge

Why a linear model?
The shape of the curves is known from physics, so the inputs already contain it: t, t^2 and t^3 for
the voltage drop, e^(-t/tau) for heating, and V0, V0*t, V0*t^2 because a half-full battery starts
lower and drops faster near the end. The model only learns the mixture, which keeps it fast and
explainable. In healthy flights the V0 terms reduce the voltage residual deviation from 0.37 V to
0.034 V (sensor noise is 0.03 V); without them a half-full battery would look like a fault.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from fault_detection.dataset import SENSORS

TIME_SCALE_S = 600.0
HEATING_TIME_CONSTANTS_S = [60, 150, 300]
FULL_BATTERY_VOLTAGE = 16.6
RESIDUAL_COLUMNS = [f"r_{sensor}" for sensor in SENSORS]


def condition_matrix(df: pd.DataFrame, voltage_range: tuple[float, float]) -> np.ndarray:
    t = df["flight_time_s"].values / TIME_SCALE_S
    initial_temperature = df["initial_temperature_C"].values
    # Polynomial terms grow quickly outside the training range: an overshoot of only 0.04 V caused a
    # false battery alarm at the end of a flight. Small overshoots are pulled back to the edge.
    initial_voltage = np.clip(df["initial_voltage_V"].values, *voltage_range)
    v = initial_voltage - FULL_BATTERY_VOLTAGE
    columns = [t, t ** 2, initial_temperature, v, v * t, v * t ** 2, t ** 3]
    for tau in HEATING_TIME_CONSTANTS_S:
        decay = np.exp(-df["flight_time_s"].values / tau)
        columns += [decay, initial_temperature * decay]     # T = T_inf - (T_inf - T0) * e^(-t/tau)
    return np.column_stack(columns)


class HealthyRegression:
    def __init__(self, alpha: float = 1e-3):
        self.model = Ridge(alpha=alpha)

    def fit(self, healthy_rows: pd.DataFrame) -> "HealthyRegression":
        initial_voltage = healthy_rows["initial_voltage_V"]
        self.voltage_range = (float(initial_voltage.min()), float(initial_voltage.max()))
        self.model.fit(condition_matrix(healthy_rows, self.voltage_range), healthy_rows[SENSORS].values)
        return self

    def residuals(self, df: pd.DataFrame) -> pd.DataFrame:
        """r = x - f(c). A positive residual means the measurement is higher than expected."""
        expected = self.model.predict(condition_matrix(df, self.voltage_range))
        return pd.DataFrame(df[SENSORS].values - expected, columns=RESIDUAL_COLUMNS, index=df.index)


def out_of_fold_residuals(training_rows: pd.DataFrame, n_folds: int = 5) -> pd.DataFrame:
    """
    Residuals of the training flights, each computed by a model that never saw that flight.

    Residuals of flights the model was fitted on are too small, which would make the Mahalanobis
    model believe that normal behaviour is narrower than it really is.
    """
    residuals = pd.DataFrame(index=training_rows.index, columns=RESIDUAL_COLUMNS, dtype=float)
    folds = GroupKFold(n_splits=n_folds).split(training_rows, groups=training_rows["flight_id"])
    for fit_rows, held_out_rows in folds:
        fit_part = training_rows.iloc[fit_rows]
        model = HealthyRegression().fit(fit_part[fit_part["healthy"] == 1])
        held_out = training_rows.iloc[held_out_rows]
        residuals.loc[held_out.index] = model.residuals(held_out).values
    return residuals
