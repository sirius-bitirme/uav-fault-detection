"""
Step 3: Random Forest, which fault does the deviation look like?

One binary model per fault instead of a single multi-class model, because
- every fault gets its own threshold and calibration,
- two models can both say "present" when two faults overlap (multi-label),
- "none of them is confident enough" is easy to express, which leads to the UNKNOWN state.

Raw forest scores are not probabilities, so they are corrected with isotonic regression on the
calibration set. The decision threshold of every fault is chosen on the same set.
"""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import f1_score

CANDIDATE_THRESHOLDS = np.linspace(0.2, 0.9, 29)


class FaultClassifier:
    def __init__(self, fault_codes: list[int], n_trees: int = 300, seed: int = 0):
        self.fault_codes = list(fault_codes)
        self.n_trees = n_trees
        self.seed = seed
        self.forests: dict[int, RandomForestClassifier] = {}
        self.calibrated: dict[int, CalibratedClassifierCV] = {}
        self.thresholds: dict[int, float] = {}

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> "FaultClassifier":
        """labels: boolean (rows, faults) matrix, columns in the order of fault_codes."""
        for i, code in enumerate(self.fault_codes):
            forest = RandomForestClassifier(
                n_estimators=self.n_trees,
                min_samples_leaf=5,                 # no leaves that memorise a single row
                class_weight="balanced_subsample",  # faulty rows are the minority
                n_jobs=-1, random_state=self.seed)
            self.forests[code] = forest.fit(features, labels[:, i].astype(int))
        return self

    def calibrate(self, features: pd.DataFrame, labels: np.ndarray) -> "FaultClassifier":
        for i, code in enumerate(self.fault_codes):
            target = labels[:, i].astype(int)
            model = CalibratedClassifierCV(FrozenEstimator(self.forests[code]), method="isotonic")
            self.calibrated[code] = model.fit(features, target)
            probability = model.predict_proba(features)[:, 1]
            scores = [f1_score(target, probability >= threshold, zero_division=0)
                      for threshold in CANDIDATE_THRESHOLDS]
            self.thresholds[code] = float(CANDIDATE_THRESHOLDS[int(np.argmax(scores))])
        return self

    def probabilities(self, features: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of every fault, columns in the order of fault_codes."""
        return np.column_stack([self.calibrated[code].predict_proba(features)[:, 1]
                                for code in self.fault_codes])

    def threshold_array(self) -> np.ndarray:
        return np.array([self.thresholds[code] for code in self.fault_codes])

    def top_features(self, columns: list[str], code: int, count: int = 5) -> list[tuple[str, float]]:
        """The most important features for one fault, for explainability."""
        importance = self.forests[code].feature_importances_
        order = np.argsort(importance)[::-1][:count]
        return [(columns[i], round(float(importance[i]), 3)) for i in order]
