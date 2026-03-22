"""
Isolation Forest for sudden stake increase detection.
Unsupervised — no labels required.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib


class StakeAnomalyDetector:
    """Detects abnormal stake patterns using Isolation Forest."""

    FEATURE_NAMES = [
        "stake_zscore_vs_30d",
        "stake_ratio_to_daily_avg",      # stake_sum_last_30min / avg_daily_stake
        "max_stake_ratio_to_lifetime",   # max_single_stake_session / lifetime_max
        "deposit_during_session",
        "session_duration_min",
    ]

    def __init__(self, contamination: float = 0.02, n_estimators: int = 300):
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        )

    def fit(self, X: np.ndarray) -> "StakeAnomalyDetector":
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """
        Return anomaly scores in [0, 1].
        Higher = more anomalous.
        """
        X_scaled = self.scaler.transform(X)
        # decision_function returns negative for anomalies
        raw_scores = self.model.decision_function(X_scaled)
        # Normalize to [0, 1] where 1 = most anomalous
        return 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-8)

    def predict(self, X: np.ndarray, threshold: float = 0.8) -> np.ndarray:
        """Binary anomaly prediction."""
        return (self.score(X) >= threshold).astype(int)

    def save(self, path: str) -> None:
        joblib.dump({"model": self.model, "scaler": self.scaler}, path)

    @classmethod
    def load(cls, path: str) -> "StakeAnomalyDetector":
        data = joblib.load(path)
        detector = cls()
        detector.model = data["model"]
        detector.scaler = data["scaler"]
        return detector
