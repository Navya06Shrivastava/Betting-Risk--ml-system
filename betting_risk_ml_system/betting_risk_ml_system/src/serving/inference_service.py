"""
Real-time inference service. Receives bet events, computes features,
runs all models, and returns risk decisions.

Production deployment: FastAPI behind K8s with horizontal autoscaling.
"""

import time
import logging
import numpy as np
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class BetEvent:
    customer_id: str
    bet_id: str
    stake: float
    odds: float
    sport_id: str
    event_id: str
    is_live: bool
    timestamp: float


@dataclass
class InferenceResult:
    bet_id: str
    customer_id: str
    risk_score: float
    risk_tier: str
    action: str
    components: dict[str, float]
    latency_ms: float


class RiskInferenceService:
    """
    Orchestrates feature retrieval and model inference for each bet event.

    In production, each model runs as an ONNX/TorchScript artifact
    loaded at startup. Feature store calls go to Redis (Feast online).
    """

    def __init__(
        self,
        feature_store,       # Feast online store client
        xgb_chase_model,     # ONNX runtime session
        xgb_arb_model,       # ONNX runtime session
        lstm_model,          # TorchScript model
        iforest_model,       # ONNX runtime session
        ensemble_scorer,     # EnsembleScorer instance
        session_state_store, # Redis/Flink state for session features
    ):
        self.feature_store = feature_store
        self.xgb_chase = xgb_chase_model
        self.xgb_arb = xgb_arb_model
        self.lstm = lstm_model
        self.iforest = iforest_model
        self.ensemble = ensemble_scorer
        self.session_store = session_state_store

    def score_bet(self, event: BetEvent) -> InferenceResult:
        """Score a single bet event end-to-end."""
        t0 = time.perf_counter()

        # 1. Retrieve features
        customer_features = self._get_customer_features(event.customer_id)
        market_features = self._get_market_features(event)
        session_features = self._get_session_features(event)

        # 2. Build feature vectors per model
        tabular_vec = self._build_tabular_vector(customer_features, market_features, session_features)
        sequence_vec = self._get_bet_sequence(event.customer_id)
        anomaly_vec = self._build_anomaly_vector(session_features, customer_features)

        # 3. Run models (in production, these are parallel async calls)
        xgb_chase_score = self._run_onnx(self.xgb_chase, tabular_vec)
        xgb_arb_score = self._run_onnx(self.xgb_arb, tabular_vec)
        lstm_scores = self._run_lstm(sequence_vec)
        iforest_score = self._run_onnx(self.iforest, anomaly_vec)

        # 4. Ensemble scoring with context
        context = self._build_context(customer_features, market_features)
        result = self.ensemble.evaluate(
            customer_id=event.customer_id,
            xgb_chase=xgb_chase_score,
            xgb_arb=xgb_arb_score,
            lstm_scores=lstm_scores,
            iforest_score=iforest_score,
            context=context,
        )

        latency_ms = (time.perf_counter() - t0) * 1000

        # 5. Log for monitoring and audit
        self._log_prediction(event, result, latency_ms)

        return InferenceResult(
            bet_id=event.bet_id,
            customer_id=event.customer_id,
            risk_score=result.score,
            risk_tier=result.tier.value,
            action=result.action,
            components=result.components,
            latency_ms=latency_ms,
        )

    # --- Private helpers (stubs — real implementations depend on infra) ---

    def _get_customer_features(self, customer_id: str) -> dict[str, Any]:
        """Fetch from Feast online store (Redis)."""
        return self.feature_store.get_online_features(
            entity_rows=[{"customer_id": customer_id}],
            features=["customer_features:avg_stake_amount", "customer_features:std_stake_amount"],
        ).to_dict()

    def _get_market_features(self, event: BetEvent) -> dict[str, float]:
        return {
            "odds_decimal": event.odds,
            "is_live_bet": float(event.is_live),
            "selection_implied_prob": 1.0 / event.odds,
        }

    def _get_session_features(self, event: BetEvent) -> dict[str, float]:
        """Fetch from Flink session state via Redis."""
        return self.session_store.get(event.customer_id) or {}

    def _get_bet_sequence(self, customer_id: str) -> np.ndarray:
        """Get last 50 bets as sequence for LSTM. Zero-padded."""
        raw = self.session_store.get_sequence(customer_id, max_len=50)
        if raw is None:
            return np.zeros((1, 50, 7), dtype=np.float32)
        return np.array(raw, dtype=np.float32).reshape(1, -1, 7)

    def _build_tabular_vector(self, customer: dict, market: dict, session: dict) -> np.ndarray:
        """Concatenate all tabular features into a single vector."""
        values = list(customer.values()) + list(market.values()) + list(session.values())
        return np.array(values, dtype=np.float32).reshape(1, -1)

    def _build_anomaly_vector(self, session: dict, customer: dict) -> np.ndarray:
        """Extract the 5 features used by Isolation Forest."""
        return np.array([
            session.get("stake_zscore_vs_30d", 0),
            session.get("stake_sum_last_30min", 0) / max(customer.get("avg_daily_stake", 1), 1),
            session.get("max_single_stake_session", 0) / max(customer.get("lifetime_max_stake", 1), 1),
            session.get("deposit_during_session", 0),
            session.get("session_duration_min", 0),
        ], dtype=np.float32).reshape(1, -1)

    def _run_onnx(self, session, X: np.ndarray) -> float:
        """Run ONNX inference. Returns probability score."""
        result = session.run(None, {"input": X})
        return float(result[1][0][1])  # probabilities, class 1

    def _run_lstm(self, X: np.ndarray) -> np.ndarray:
        """Run TorchScript LSTM. Returns 4 scores."""
        import torch
        with torch.no_grad():
            tensor = torch.FloatTensor(X)
            output = self.lstm(tensor)
        return output.numpy().flatten()

    def _build_context(self, customer: dict, market: dict) -> dict:
        return {
            "vip_tier": customer.get("vip_tier"),
            "sharp_bettor": customer.get("sharp_bettor_tag", False),
            "event_tier": market.get("league_tier"),
            "is_final": market.get("is_final", False),
        }

    def _log_prediction(self, event: BetEvent, result: Any, latency_ms: float) -> None:
        logger.info(
            "prediction",
            extra={
                "bet_id": event.bet_id,
                "customer_id": event.customer_id,
                "risk_score": result.score,
                "tier": result.tier.value,
                "action": result.action,
                "latency_ms": round(latency_ms, 2),
                "components": result.components,
            },
        )
