"""
FastAPI serving layer for the betting risk detection system.
Loads trained model artifacts and exposes scoring endpoints.

Usage:
    uvicorn src.api.app:app --host 0.0.0.0 --port 8000
"""

import time
import logging
import numpy as np
import torch
import joblib
import xgboost as xgb
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

from src.models.lstm_detector import LSTMMultiLabelClassifier
from src.models.anomaly_detector import StakeAnomalyDetector
from src.scoring.ensemble_scorer import EnsembleScorer

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("artifacts")


# ── Request / Response schemas ───────────────────────────────────────

class BetRequest(BaseModel):
    """Single bet scoring request."""
    customer_id: str
    bet_id: str
    stake: float = Field(gt=0)
    odds_decimal: float = Field(gt=1.0)
    sport_id: str = "football"
    league_tier: int = Field(default=2, ge=1, le=4)
    is_live_bet: bool = False
    # Session context (would come from real-time feature engine)
    consecutive_losses: int = Field(default=0, ge=0)
    session_duration_min: float = Field(default=0, ge=0)
    session_bet_count: int = Field(default=1, ge=1)
    deposit_during_session: bool = False
    # Customer context
    avg_stake_30d: float = Field(default=50.0, gt=0)
    std_stake_30d: float = Field(default=20.0, gt=0)
    account_age_days: int = Field(default=365, ge=0)
    lifetime_deposit_total: float = Field(default=5000.0, ge=0)
    vip_tier: Optional[str] = None
    sharp_bettor: bool = False
    # Bet sequence (last N bets as flat array, optional)
    bet_sequence: Optional[list[list[float]]] = None


class RiskResponse(BaseModel):
    bet_id: str
    customer_id: str
    risk_score: float
    risk_tier: str
    action: str
    components: dict[str, float]
    top_drivers: list[str]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    models_loaded: dict[str, bool]


class BatchRequest(BaseModel):
    bets: list[BetRequest]


class BatchResponse(BaseModel):
    results: list[RiskResponse]
    total_latency_ms: float


# ── Model registry (loaded at startup) ──────────────────────────────

class ModelRegistry:
    """Holds all loaded model artifacts."""

    def __init__(self):
        self.xgb_chase: Optional[xgb.XGBClassifier] = None
        self.xgb_arb: Optional[xgb.XGBClassifier] = None
        self.lstm: Optional[LSTMMultiLabelClassifier] = None
        self.iforest: Optional[StakeAnomalyDetector] = None
        self.ensemble: Optional[EnsembleScorer] = None
        self.feature_builder = None
        self.device = torch.device("cpu")

    def load(self, artifacts_dir: Path) -> dict[str, bool]:
        """Load all artifacts. Returns status per model."""
        status = {}

        try:
            self.xgb_chase = xgb.XGBClassifier()
            self.xgb_chase.load_model(str(artifacts_dir / "xgb_chase.json"))
            status["xgb_chase"] = True
        except Exception as e:
            logger.warning("Failed to load xgb_chase: %s", e)
            status["xgb_chase"] = False

        try:
            self.xgb_arb = xgb.XGBClassifier()
            self.xgb_arb.load_model(str(artifacts_dir / "xgb_arb.json"))
            status["xgb_arb"] = True
        except Exception as e:
            logger.warning("Failed to load xgb_arb: %s", e)
            status["xgb_arb"] = False

        try:
            self.lstm = LSTMMultiLabelClassifier(input_dim=7, n_labels=4)
            self.lstm.load_state_dict(torch.load(artifacts_dir / "lstm_classifier.pt", map_location="cpu"))
            self.lstm.eval()
            status["lstm"] = True
        except Exception as e:
            logger.warning("Failed to load LSTM: %s", e)
            status["lstm"] = False

        try:
            self.iforest = StakeAnomalyDetector.load(str(artifacts_dir / "iforest.joblib"))
            status["iforest"] = True
        except Exception as e:
            logger.warning("Failed to load iforest: %s", e)
            status["iforest"] = False

        try:
            self.ensemble = joblib.load(artifacts_dir / "ensemble_scorer.joblib")
            status["ensemble"] = True
        except Exception as e:
            logger.warning("Failed to load ensemble: %s", e)
            status["ensemble"] = False

        try:
            self.feature_builder = joblib.load(artifacts_dir / "feature_builder.joblib")
            status["feature_builder"] = True
        except Exception as e:
            logger.warning("Failed to load feature_builder: %s", e)
            status["feature_builder"] = False

        return status

    @property
    def is_ready(self) -> bool:
        return all([self.xgb_chase, self.xgb_arb, self.lstm, self.iforest, self.ensemble])


registry = ModelRegistry()


# ── App lifecycle ────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading model artifacts from %s...", ARTIFACTS_DIR)
    status = registry.load(ARTIFACTS_DIR)
    for model_name, loaded in status.items():
        logger.info("  %s: %s", model_name, "OK" if loaded else "FAILED")
    if not registry.is_ready:
        logger.warning("Not all models loaded. Some endpoints may return errors.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Betting Risk Detection API",
    version="1.0.0",
    description="Real-time ML-powered risk scoring for betting behaviour",
    lifespan=lifespan,
)


# ── Scoring logic ───────────────────────────────────────────────────

def build_tabular_features(req: BetRequest) -> np.ndarray:
    """Build a tabular feature vector from the request."""
    stake_zscore = (req.stake - req.avg_stake_30d) / max(req.std_stake_30d, 1)
    implied_prob = 1.0 / req.odds_decimal

    features = [
        req.account_age_days,
        req.lifetime_deposit_total,
        req.lifetime_deposit_total * 0.6,   # estimated withdrawal
        req.lifetime_deposit_total / max(req.lifetime_deposit_total * 0.6, 1),  # dep/wd ratio
        req.avg_stake_30d,
        req.std_stake_30d,
        req.stake,                          # current stake as max proxy
        req.session_bet_count * 10,         # estimated total bets
        req.stake * req.session_bet_count,  # estimated total staked
        0.45,                               # estimated win rate
        max(1, req.session_bet_count // 10),  # estimated sessions
        float(req.session_bet_count),       # avg session bets
        req.consecutive_losses,
        0,                                  # arb bet count (unknown for single bet)
        0.1,                                # late night pct estimate
        int(req.deposit_during_session),
        1.2,                                # sport entropy estimate
        0,                                  # RG flags
        {"low": 0, "medium": 1, "high": 2}.get("low", 0),  # KYC
        0,                                  # self exclusion
    ]
    return np.array(features, dtype=np.float32).reshape(1, -1)


def build_anomaly_features(req: BetRequest) -> np.ndarray:
    """Build Isolation Forest feature vector."""
    stake_zscore = (req.stake - req.avg_stake_30d) / max(req.std_stake_30d, 1)
    return np.array([
        stake_zscore,
        req.stake / max(req.avg_stake_30d, 1),
        req.stake / max(req.lifetime_deposit_total * 0.01, 1),  # ratio to lifetime
        int(req.deposit_during_session),
        req.session_duration_min,
    ], dtype=np.float32).reshape(1, -1)


def build_sequence(req: BetRequest) -> np.ndarray:
    """Build LSTM sequence input. Uses provided sequence or creates a single-bet one."""
    seq_len = 50
    if req.bet_sequence and len(req.bet_sequence) > 0:
        seq = np.array(req.bet_sequence, dtype=np.float32)[-seq_len:]
        if len(seq) < seq_len:
            pad = np.zeros((seq_len - len(seq), 7))
            seq = np.vstack([pad, seq])
        return seq.reshape(1, seq_len, 7)

    # Single bet — mostly zeros
    seq = np.zeros((seq_len, 7), dtype=np.float32)
    stake_norm = (req.stake - req.avg_stake_30d) / max(req.std_stake_30d, 1)
    odds_norm = (req.odds_decimal - 3.0) / 2.0  # rough normalization
    seq[-1] = [stake_norm, odds_norm, 0.0, 0.0, 0.0, float(req.is_live_bet), 0.0]
    return seq.reshape(1, seq_len, 7)


def score_single(req: BetRequest) -> RiskResponse:
    """Score a single bet request through all models."""
    t0 = time.perf_counter()

    # Build features
    X_tab = build_tabular_features(req)
    X_anom = build_anomaly_features(req)
    X_seq = build_sequence(req)

    # XGBoost predictions
    xgb_chase_score = float(registry.xgb_chase.predict_proba(X_tab)[0, 1])
    xgb_arb_score = float(registry.xgb_arb.predict_proba(X_tab)[0, 1])

    # LSTM prediction
    with torch.no_grad():
        lstm_input = torch.FloatTensor(X_seq).to(registry.device)
        lstm_scores = registry.lstm(lstm_input).cpu().numpy().flatten()

    # Isolation Forest
    iforest_score = float(registry.iforest.score(X_anom)[0])

    # Ensemble
    context = {
        "vip_tier": req.vip_tier,
        "sharp_bettor": req.sharp_bettor,
        "event_tier": req.league_tier,
        "is_final": False,
    }
    result = registry.ensemble.evaluate(
        customer_id=req.customer_id,
        xgb_chase=xgb_chase_score,
        xgb_arb=xgb_arb_score,
        lstm_scores=lstm_scores,
        iforest_score=iforest_score,
        context=context,
    )

    latency_ms = (time.perf_counter() - t0) * 1000

    return RiskResponse(
        bet_id=req.bet_id,
        customer_id=req.customer_id,
        risk_score=round(result.score, 4),
        risk_tier=result.tier.value,
        action=result.action,
        components={k: round(v, 4) for k, v in result.components.items()},
        top_drivers=result.top_drivers,
        latency_ms=round(latency_ms, 2),
    )


# ── Endpoints ────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok" if registry.is_ready else "degraded",
        models_loaded={
            "xgb_chase": registry.xgb_chase is not None,
            "xgb_arb": registry.xgb_arb is not None,
            "lstm": registry.lstm is not None,
            "iforest": registry.iforest is not None,
            "ensemble": registry.ensemble is not None,
        },
    )


@app.post("/score", response_model=RiskResponse)
async def score_bet(req: BetRequest):
    if not registry.is_ready:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return score_single(req)


@app.post("/score/batch", response_model=BatchResponse)
async def score_batch(req: BatchRequest):
    if not registry.is_ready:
        raise HTTPException(status_code=503, detail="Models not loaded")
    t0 = time.perf_counter()
    results = [score_single(bet) for bet in req.bets]
    total_ms = (time.perf_counter() - t0) * 1000
    return BatchResponse(results=results, total_latency_ms=round(total_ms, 2))


@app.get("/models/metrics")
async def get_metrics():
    """Return training metrics from last pipeline run."""
    import json
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="No metrics found. Run training pipeline first.")
    with open(metrics_path) as f:
        return json.load(f)
