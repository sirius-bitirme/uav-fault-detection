"""Everything train.py learns, stored in a single file, plus the training range it is valid for."""

from dataclasses import dataclass
from pathlib import Path

import joblib

from fault_detection.classifier import FaultClassifier
from fault_detection.dbn import DynamicBayesNet
from fault_detection.health_index import HealthIndex
from fault_detection.paths import MODEL_PATH
from fault_detection.physical_fdi import PhysicalFDI
from fault_detection.regression import HealthyRegression
from fault_detection.root_cause import RootCauseModel


@dataclass
class ModelBundle:
    regression: HealthyRegression
    health_index: HealthIndex
    classifier: FaultClassifier
    root_cause: RootCauseModel
    fdi: PhysicalFDI
    dbn: DynamicBayesNet
    initial_voltage_range: tuple[float, float]
    training_flights: list[tuple[float, float]]     # (initial voltage, duration in s) of every flight
    dataset: str = ""
    version: str = ""
    macro_f1: float = 0.0

    @property
    def fault_codes(self) -> list[int]:
        return self.root_cause.fault_codes

    @property
    def fault_names(self) -> dict[int, str]:
        return self.root_cause.fault_names

    @property
    def max_duration_s(self) -> float:
        return max(duration for _, duration in self.training_flights)

    def covers_voltage(self, initial_voltage: float) -> bool:
        low, high = self.initial_voltage_range
        return low <= initial_voltage <= high

    def allowed_duration(self, initial_voltage: float, tolerance: float = 0.1) -> float:
        """
        How many seconds the models may decide for a flight with this initial voltage.

        Flights that start with less charge reach 14.0 V sooner, so they are shorter in training as
        well. The limit is the longest training flight that started at this voltage or lower.
        """
        durations = [duration for voltage, duration in self.training_flights
                     if voltage <= initial_voltage + tolerance]
        return max(durations) if durations else min(duration for _, duration in self.training_flights)

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = MODEL_PATH) -> "ModelBundle":
        """Only load files you created yourself: joblib (pickle) files can run code when loaded."""
        if not path.exists():
            raise SystemExit(f"{path} not found. Train the model first: python train.py")
        return joblib.load(path)
