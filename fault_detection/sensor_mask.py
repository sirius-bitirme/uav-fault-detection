"""
Fault detection without the frozen sensors. The trained models stay as they are.

- Health index: the lost features get the value expected from the remaining ones (the conditional mean of
  the healthy distribution). The Mahalanobis distance is then exactly that of the remaining sensors.
- Signature weights: the lost features are left out of the least squares problem.
- Random Forest: needs a complete input, so the lost features are filled with what the signature
  weights predict for them.

Some faults cannot be judged any more: without the vibration sensor nothing separates a propeller
fault from noise in the sound. A fault is only judged while most of its signature is still measured;
for the others no name is given, instead of guessing one. Such a fault still leaves traces in the
remaining sensors, which the Random Forest may take for another fault (thermal stress without the
temperature sensor looks like a weak battery fault). Another name is therefore only accepted if its
signature explains more of the deviation than the faults that cannot be judged, and if the faults that
can be judged fit the measurements clearly better (MIN_FIT_ADVANTAGE).
"""

import numpy as np
from scipy.optimize import nnls

from fault_detection.dataset import SENSORS
from fault_detection.model_bundle import ModelBundle

# Share of the squared signature that must still be measured. In the trained model every fault keeps
# either more than 90% or less than 13% of it, so the exact value does not matter.
MIN_MEASURED_SHARE = 0.5
# The fit without the unjudged faults must have at most half the error of the fit with only those. In
# simulated phase faults without temperature the wrong name stays below 2; a real propeller fault
# passes 3 soon after its start and reaches 10 to 80.
MIN_FIT_ADVANTAGE = 2.0


class SensorMask:
    def __init__(self, bundle: ModelBundle, lost_sensors: tuple[str, ...]):
        self.scaler = bundle.health_index.scaler
        self.lost_sensors = lost_sensors
        # Order of the features: the means of all sensors, then their deviations.
        self.lost = np.array([sensor in lost_sensors for sensor in SENSORS] * 2)
        self.signatures = bundle.root_cause.signatures
        energy = self.signatures ** 2
        self.is_judged = energy[~self.lost].sum(axis=0) >= MIN_MEASURED_SHARE * energy.sum(axis=0)

        covariance = bundle.health_index.covariance
        self.center, precision = covariance.location_, covariance.precision_
        self.from_measured = -np.linalg.solve(precision[np.ix_(self.lost, self.lost)],
                                              precision[np.ix_(self.lost, ~self.lost)])

    def healthy_guess(self, standardized: np.ndarray) -> np.ndarray:
        """Standardized residual features (1, features); the lost ones do not add to the distance."""
        filled = standardized.copy()
        deviation = standardized[0, ~self.lost] - self.center[~self.lost]
        filled[0, self.lost] = self.center[self.lost] + self.from_measured @ deviation
        return filled

    def weights(self, standardized: np.ndarray) -> np.ndarray:
        """Severity of every fault from the measured features only, shape (1, faults)."""
        return nnls(self.signatures[~self.lost], standardized[0, ~self.lost])[0][None]

    def is_supported(self, standardized: np.ndarray) -> np.ndarray:
        """Per fault: may the classifier name it now?"""
        if self.is_judged.all():
            return self.is_judged
        signatures, measured = self.signatures[~self.lost], standardized[0, ~self.lost]
        size = self.weights(standardized)[0] * np.linalg.norm(signatures, axis=0)
        _, error_judged = nnls(signatures[:, self.is_judged], measured)
        _, error_not_judged = nnls(signatures[:, ~self.is_judged], measured)
        return self.is_judged & (size > size[~self.is_judged].max()) & (MIN_FIT_ADVANTAGE * error_judged < error_not_judged)

    def explained_ratio(self, standardized: np.ndarray, weights: np.ndarray) -> float:
        measured = standardized[0, ~self.lost]
        unexplained = ((measured - self.signatures[~self.lost] @ weights[0]) ** 2).sum()
        return float(1 - unexplained / max((measured ** 2).sum(), 1e-9))

    def classifier_input(self, raw: np.ndarray, residual: np.ndarray,
                         expected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        raw, residual: window features (means, then deviations) of the measurements and the residuals.
        expected: (seconds, sensors) healthy values of the window. Returns both with the lost ones filled.
        """
        standardized = (residual - self.scaler.mean_) / self.scaler.scale_
        predicted = self.signatures @ (self.weights(standardized[None])[0] * self.is_judged)
        raw, residual = raw.copy(), residual.copy()
        residual[self.lost] = (self.scaler.mean_ + predicted * self.scaler.scale_)[self.lost]
        n = len(SENSORS)
        mean = expected.mean(0) + residual[:n]
        deviation = np.hypot(expected.std(0, ddof=1), residual[n:])
        raw[self.lost] = np.concatenate([mean, deviation])[self.lost]
        return raw, residual
