"""
End-to-end training pipeline.
Generates synthetic data, builds features, trains all models,
evaluates them, and saves artifacts for the serving layer.

Usage:
    python -m src.pipeline.train_pipeline
"""

import os
import json
import logging
import numpy as np
import joblib
import torch
from pathlib import Path

from src.data.synthetic_generator import SyntheticBettingDataGenerator, GeneratorConfig
from src.data.feature_builder import FeatureBuilder
from src.models.xgboost_detector import XGBoostRiskDetector
from src.models.lstm_detector import LSTMMultiLabelClassifier, LSTMTrainer
from src.models.anomaly_detector import StakeAnomalyDetector
from src.scoring.ensemble_scorer import EnsembleScorer
from src.evaluation.metrics import compute_metrics, find_optimal_threshold

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("artifacts")


def run_pipeline(
    n_customers: int = 2000,
    xgb_trials: int = 10,       # low for demo speed; use 50+ in prod
    lstm_epochs: int = 20,
    seed: int = 42,
) -> dict:
    """
    Full training pipeline. Returns metrics dict.
    """
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    metrics_all = {}

    # ── Step 1: Generate synthetic data ──────────────────────────────
    logger.info("Generating synthetic data for %d customers...", n_customers)
    config = GeneratorConfig(n_customers=n_customers, seed=seed)
    generator = SyntheticBettingDataGenerator(config)
    bets_df, customers_df = generator.generate()

    logger.info("Generated %d bets across %d customers", len(bets_df), len(customers_df))
    logger.info("Label distribution:\n%s", customers_df[
        ["label_loss_chase", "label_stake_spike", "label_arb", "label_addiction", "label_any_risk"]
    ].sum().to_string())

    # Save raw data
    bets_df.to_parquet(ARTIFACTS_DIR / "bets.parquet", index=False)
    customers_df.to_parquet(ARTIFACTS_DIR / "customers.parquet", index=False)

    # ── Step 2: Build features ───────────────────────────────────────
    logger.info("Building features...")
    fb = FeatureBuilder()

    X_tabular, labels = fb.build_tabular(customers_df, fit=True)
    X_anomaly = fb.build_anomaly_features(customers_df)
    X_sequences, seq_customer_ids = fb.build_sequences(bets_df, seq_len=50)

    # Build LSTM labels aligned with sequence customer order
    cust_label_map = customers_df.set_index("customer_id")[
        ["label_loss_chase", "label_stake_spike", "label_arb", "label_addiction"]
    ].to_dict("index")
    y_lstm = np.array([
        [cust_label_map[cid]["label_loss_chase"], cust_label_map[cid]["label_stake_spike"],
         cust_label_map[cid]["label_arb"], cust_label_map[cid]["label_addiction"]]
        for cid in seq_customer_ids
    ], dtype=np.float32)

    # Save feature builder for serving
    joblib.dump(fb, ARTIFACTS_DIR / "feature_builder.joblib")
    logger.info("Tabular shape: %s, Sequences shape: %s, Anomaly shape: %s",
                X_tabular.shape, X_sequences.shape, X_anomaly.shape)

    # ── Step 3: Train XGBoost — Loss Chasing ─────────────────────────
    logger.info("Training XGBoost loss-chase detector...")
    xgb_chase = XGBoostRiskDetector("loss_chase", n_trials=xgb_trials)
    train_metrics = xgb_chase.train(X_tabular, labels["loss_chase"])
    logger.info("XGBoost chase train metrics: %s", train_metrics)

    chase_preds = xgb_chase.predict(X_tabular)
    chase_metrics = compute_metrics(labels["loss_chase"], chase_preds)
    metrics_all["xgb_chase"] = {
        "aucpr": chase_metrics.aucpr,
        "f2": chase_metrics.f2_score,
        "precision_at_recall_80": chase_metrics.precision_at_recall_80,
    }
    logger.info("XGBoost chase eval: AUCPR=%.4f, F2=%.4f", chase_metrics.aucpr, chase_metrics.f2_score)

    # Save XGBoost chase model
    xgb_chase.model.save_model(str(ARTIFACTS_DIR / "xgb_chase.json"))

    # ── Step 4: Train XGBoost — Arbitrage ────────────────────────────
    logger.info("Training XGBoost arbitrage detector...")
    xgb_arb = XGBoostRiskDetector("arb", n_trials=xgb_trials)
    arb_train_metrics = xgb_arb.train(X_tabular, labels["arb"])
    logger.info("XGBoost arb train metrics: %s", arb_train_metrics)

    arb_preds = xgb_arb.predict(X_tabular)
    arb_metrics = compute_metrics(labels["arb"], arb_preds)
    metrics_all["xgb_arb"] = {
        "aucpr": arb_metrics.aucpr,
        "f2": arb_metrics.f2_score,
    }
    logger.info("XGBoost arb eval: AUCPR=%.4f, F2=%.4f", arb_metrics.aucpr, arb_metrics.f2_score)

    xgb_arb.model.save_model(str(ARTIFACTS_DIR / "xgb_arb.json"))

    # ── Step 5: Train LSTM multi-label classifier ────────────────────
    logger.info("Training LSTM multi-label classifier...")
    lstm_model = LSTMMultiLabelClassifier(input_dim=7, n_labels=4)
    lstm_trainer = LSTMTrainer(lstm_model, lr=1e-3)
    history = lstm_trainer.train_classifier(X_sequences, y_lstm, epochs=lstm_epochs, patience=5)
    logger.info("LSTM training history (AUCPR): %s", [round(h, 4) for h in history[-5:]])

    # Save LSTM
    torch.save(lstm_model.state_dict(), ARTIFACTS_DIR / "lstm_classifier.pt")

    # Evaluate LSTM per head
    lstm_model.eval()
    with torch.no_grad():
        lstm_preds = lstm_model(torch.FloatTensor(X_sequences).to(lstm_trainer.device)).cpu().numpy()

    label_names = ["loss_chase", "stake_spike", "arb", "addiction"]
    for i, name in enumerate(label_names):
        from sklearn.metrics import average_precision_score
        aucpr = average_precision_score(y_lstm[:, i], lstm_preds[:, i])
        metrics_all[f"lstm_{name}"] = {"aucpr": round(aucpr, 4)}
        logger.info("LSTM %s AUCPR: %.4f", name, aucpr)

    # ── Step 6: Train Isolation Forest ───────────────────────────────
    logger.info("Training Isolation Forest for stake anomaly detection...")
    iforest = StakeAnomalyDetector(contamination=0.05, n_estimators=200)
    iforest.fit(X_anomaly)
    iforest.save(str(ARTIFACTS_DIR / "iforest.joblib"))

    anomaly_scores = iforest.score(X_anomaly)
    logger.info("Isolation Forest — anomaly score stats: mean=%.3f, std=%.3f, >0.8 count=%d",
                anomaly_scores.mean(), anomaly_scores.std(), (anomaly_scores > 0.8).sum())

    # ── Step 7: Build ensemble scorer ────────────────────────────────
    logger.info("Building ensemble scorer...")
    ensemble = EnsembleScorer()

    # Compute ensemble scores for all customers
    ensemble_scores = []
    for i in range(len(X_tabular)):
        s = ensemble.score(
            xgb_chase=float(chase_preds[i]),
            xgb_arb=float(arb_preds[i]),
            lstm_scores=lstm_preds[i] if i < len(lstm_preds) else np.zeros(4),
            iforest_score=float(anomaly_scores[i]),
        )
        ensemble_scores.append(s)
    ensemble_scores = np.array(ensemble_scores)

    # Fit calibrator
    ensemble.fit_calibrator(ensemble_scores, labels["any_risk"])
    calibrated_scores = np.array([
        ensemble.score(float(chase_preds[i]), float(arb_preds[i]),
                       lstm_preds[i] if i < len(lstm_preds) else np.zeros(4),
                       float(anomaly_scores[i]))
        for i in range(len(X_tabular))
    ])

    ensemble_metrics = compute_metrics(labels["any_risk"], calibrated_scores)
    metrics_all["ensemble"] = {
        "aucpr": ensemble_metrics.aucpr,
        "f2": ensemble_metrics.f2_score,
        "precision_at_recall_80": ensemble_metrics.precision_at_recall_80,
        "alert_volume_per_day": ensemble_metrics.alert_volume_per_day,
        "analyst_confirmation_rate": ensemble_metrics.analyst_confirmation_rate,
    }
    logger.info("Ensemble eval: AUCPR=%.4f, F2=%.4f, Confirmation rate=%.2f%%",
                ensemble_metrics.aucpr, ensemble_metrics.f2_score,
                ensemble_metrics.analyst_confirmation_rate * 100)

    # Find optimal threshold
    opt_threshold, opt_f2 = find_optimal_threshold(labels["any_risk"], calibrated_scores)
    metrics_all["optimal_threshold"] = {"threshold": opt_threshold, "f2_at_threshold": opt_f2}
    logger.info("Optimal threshold: %.2f (F2=%.4f)", opt_threshold, opt_f2)

    # Save ensemble
    joblib.dump(ensemble, ARTIFACTS_DIR / "ensemble_scorer.joblib")

    # ── Step 8: Save metrics ─────────────────────────────────────────
    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_all, f, indent=2, default=str)

    logger.info("All artifacts saved to %s/", ARTIFACTS_DIR)
    logger.info("Pipeline complete.")

    return metrics_all


if __name__ == "__main__":
    run_pipeline()
