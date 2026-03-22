"""
Model and feature drift monitoring.
Runs daily, alerts when distributions shift beyond thresholds.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class DriftReport:
    feature_name: str
    psi: float
    is_drifted: bool
    reference_mean: float
    current_mean: float


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """
    Compute PSI between reference and current distributions.
    PSI < 0.1  → no drift
    PSI 0.1-0.2 → moderate drift
    PSI > 0.2  → significant drift
    """
    eps = 1e-6
    breakpoints = np.linspace(
        min(reference.min(), current.min()),
        max(reference.max(), current.max()),
        bins + 1,
    )

    ref_counts = np.histogram(reference, bins=breakpoints)[0] / len(reference) + eps
    cur_counts = np.histogram(current, bins=breakpoints)[0] / len(current) + eps

    psi = np.sum((cur_counts - ref_counts) * np.log(cur_counts / ref_counts))
    return float(psi)


class DriftMonitor:
    """Monitors feature and prediction drift across all model inputs."""

    def __init__(self, psi_threshold: float = 0.1):
        self.psi_threshold = psi_threshold
        self.reference_distributions: dict[str, np.ndarray] = {}

    def set_reference(self, feature_name: str, values: np.ndarray) -> None:
        self.reference_distributions[feature_name] = values

    def check_drift(self, feature_name: str, current_values: np.ndarray) -> DriftReport:
        reference = self.reference_distributions[feature_name]
        psi = population_stability_index(reference, current_values)
        return DriftReport(
            feature_name=feature_name,
            psi=psi,
            is_drifted=psi > self.psi_threshold,
            reference_mean=float(reference.mean()),
            current_mean=float(current_values.mean()),
        )

    def check_all(self, current_data: dict[str, np.ndarray]) -> list[DriftReport]:
        reports = []
        for name, values in current_data.items():
            if name in self.reference_distributions:
                reports.append(self.check_drift(name, values))
        return reports

    def get_alerts(self, current_data: dict[str, np.ndarray]) -> list[DriftReport]:
        return [r for r in self.check_all(current_data) if r.is_drifted]
