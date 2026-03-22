"""
Ensemble scorer that combines all model outputs into a single calibrated risk score.
Includes tiered action logic and false-positive mitigation.
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Optional
from sklearn.isotonic import IsotonicRegression


class RiskTier(Enum):
    NONE = "none"
    SOFT_ALERT = "soft_alert"
    COOLING_OFF = "cooling_off"
    HARD_INTERVENTION = "hard_intervention"


@dataclass
class RiskResult:
    customer_id: str
    score: float
    tier: RiskTier
    components: dict[str, float]
    top_drivers: list[str]
    action: str


class EnsembleScorer:
    """
    Weighted ensemble of all detection models.
    Weights are tuned via logistic regression on holdout analyst labels.
    """

    def __init__(
        self,
        w_chase: float = 0.30,
        w_arb: float = 0.20,
        w_lstm: float = 0.30,
        w_anomaly: float = 0.20,
    ):
        self.weights = {
            "chase": w_chase,
            "arb": w_arb,
            "lstm": w_lstm,
            "anomaly": w_anomaly,
        }
        self.calibrator: Optional[IsotonicRegression] = None

    def fit_calibrator(self, raw_scores: np.ndarray, labels: np.ndarray) -> None:
        """Fit isotonic regression calibrator on holdout set."""
        self.calibrator = IsotonicRegression(out_of_bounds="clip")
        self.calibrator.fit(raw_scores, labels)

    def score(
        self,
        xgb_chase: float,
        xgb_arb: float,
        lstm_scores: np.ndarray,  # shape (4,) — [chase, spike, arb, addiction]
        iforest_score: float,
    ) -> float:
        """Compute calibrated ensemble risk score."""
        raw = (
            self.weights["chase"] * xgb_chase
            + self.weights["arb"] * xgb_arb
            + self.weights["lstm"] * float(np.mean(lstm_scores))
            + self.weights["anomaly"] * iforest_score
        )
        if self.calibrator is not None:
            return float(self.calibrator.predict([raw])[0])
        return float(np.clip(raw, 0, 1))

    def classify(self, score: float) -> RiskTier:
        if score < 0.3:
            return RiskTier.NONE
        elif score < 0.6:
            return RiskTier.SOFT_ALERT
        elif score < 0.8:
            return RiskTier.COOLING_OFF
        else:
            return RiskTier.HARD_INTERVENTION

    def evaluate(
        self,
        customer_id: str,
        xgb_chase: float,
        xgb_arb: float,
        lstm_scores: np.ndarray,
        iforest_score: float,
        context: Optional[dict] = None,
    ) -> RiskResult:
        """Full evaluation with contextual overrides and action mapping."""
        raw_score = self.score(xgb_chase, xgb_arb, lstm_scores, iforest_score)

        # Apply contextual threshold adjustments
        adjusted_score = self._apply_overrides(raw_score, context or {})
        tier = self.classify(adjusted_score)

        components = {
            "xgb_chase": xgb_chase,
            "xgb_arb": xgb_arb,
            "lstm_mean": float(np.mean(lstm_scores)),
            "lstm_addiction": float(lstm_scores[3]) if len(lstm_scores) > 3 else 0.0,
            "iforest": iforest_score,
        }

        # Identify top risk drivers
        top_drivers = sorted(components, key=components.get, reverse=True)[:3]

        action = self._map_action(tier)

        return RiskResult(
            customer_id=customer_id,
            score=adjusted_score,
            tier=tier,
            components=components,
            top_drivers=top_drivers,
            action=action,
        )

    def _apply_overrides(self, score: float, context: dict) -> float:
        """Contextual adjustments to reduce false positives."""
        multiplier = 1.0

        if context.get("vip_tier") == "platinum":
            multiplier *= 1.3  # higher threshold for VIPs

        if context.get("event_tier") == 1 and context.get("is_final"):
            multiplier *= 1.2  # major finals = naturally higher stakes

        if context.get("sharp_bettor"):
            # Suppress arb-specific scoring for known sharps
            score *= 0.7

        # Apply: effectively raises the bar for triggering actions
        return score / max(multiplier, 1.0)

    def _map_action(self, tier: RiskTier) -> str:
        return {
            RiskTier.NONE: "no_action",
            RiskTier.SOFT_ALERT: "log_and_alert_rg_team",
            RiskTier.COOLING_OFF: "send_cooling_off_message",
            RiskTier.HARD_INTERVENTION: "apply_stake_limits_and_session_cap",
        }[tier]
