"""
Step 2: Mahalanobis distance (Ledoit-Wolf) and health index (HI).

Combines all residual window features into a single "distance from normal":
    D^2 = (r - mu)^T * Sigma^-1 * (r - mu)
Unlike the Euclidean distance it accounts for the correlation between features. A covariance matrix
estimated from little data is unstable and its inverse can blow up; Ledoit-Wolf stabilises it by
shrinking it towards the identity matrix.

HI is linear in log D^2:
- D^2 <= healthy_limit -> HI = 100   (99th percentile of the healthy calibration data)
- D^2 >= severe_limit  -> HI = 0     (median D^2 at the most severe fault level)

The model is fitted on healthy data only, so it can also flag a fault it has never seen.
"""

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler


class HealthIndex:
    def fit(self, healthy_features: pd.DataFrame) -> "HealthIndex":
        self.scaler = StandardScaler().fit(healthy_features)     # features have very different units
        self.covariance = LedoitWolf().fit(self.scaler.transform(healthy_features))
        return self

    def standardize(self, features: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(features)

    def squared_distance(self, features: pd.DataFrame) -> np.ndarray:
        return self.covariance.mahalanobis(self.standardize(features))

    def is_anomaly(self, standardized: np.ndarray) -> np.ndarray:
        """True where already standardized features lie outside the healthy region."""
        return self.covariance.mahalanobis(standardized) > self.healthy_limit

    def calibrate(self, healthy_features: pd.DataFrame, severe_features: pd.DataFrame) -> "HealthIndex":
        """Choose both limits on the calibration set; the test set is never used."""
        self.healthy_limit = np.quantile(self.squared_distance(healthy_features), 0.99)
        self.severe_limit = np.median(self.squared_distance(severe_features))
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        log_distance = np.log(self.squared_distance(features))
        log_healthy, log_severe = np.log(self.healthy_limit), np.log(self.severe_limit)
        return np.clip(100 * (1 - (log_distance - log_healthy) / (log_severe - log_healthy)), 0, 100)
