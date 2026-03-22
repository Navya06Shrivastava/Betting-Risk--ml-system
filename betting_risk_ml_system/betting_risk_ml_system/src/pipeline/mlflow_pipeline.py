"""
MLflow-integrated training pipeline.
Wraps the base pipeline with experiment tracking, model versioning,
and artifact logging.

Usage:
    python -m src.pipeline.mlflow_pipeline
"""

import json
import logging
import numpy as np
import torch
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import mlflow
    import mlflow.xgboost
    import mlflow.pytorch
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow not installed. Run: pip install mlflow")

from src.data.synthetic_generator import SyntheticBettingDataGenerator, GeneratorConfig
from src.data.feature_builder import FeatureBuilder
from src.models.xgboost_detector import XGBoostRiskDetector
from src.models.lstm_detector import LSTMMultiLabelClassifier, LSTMTrainer
from src.models.anomaly_detector import StakeAnomalyDetector
from src.scoring.ensemble_scorer import EnsembleScorer
from src.evaluation.metrics import compute_metrics, find_optimal_threshold

ARTIFACTS_DIR = Path("artifacts")


def run_mlflow_pipeline(
    experiment_name: str = "betting-risk-detection",
    n_customers: int = 2000,
    xgb_trials: int = 10,
    lstm_epochs: int = 20,
    seed: int = 42,
) -> dict:
    """Training pipeline with full MLflow tracking."""

    if not MLFLOW_AVAILABLE:
        logger.error("MLflow not available. Install with: pip install mlflow")
        # Fall back to base pipeline
        from src.pipeline.train_pipeline import run_pipeline
        return run_pipeline(n_customers=n_customers, xgb_trials=xgb_trials,
                            lstm_epochs=lstm_epochs, seed=seed)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="full-pipeline") as parent_run:
        # Log pipeline params
        mlflow.log_params({
            "n_customers": n_customers,
            "xgb_trials": xgb_trials,
            "lstm_epochs": lstm_epochs,
            "seed": seed,
        })

        # ── Data generation ──────────────────────────────────────
        config = GeneratorConfig(n_customers=n_customers, seed=seed)
        generator = SyntheticBettingDataGenerator(config)
        bets_df, customers_df = generator.generate()

        mlflow.log_params({
            "n_bets": len(bets_df),
            "n_customers_actual": len(customers_df),
            "loss_chase_count": int(customers_df["label_loss_chase"].sum()),
            "arb_count": int(customers_df["label_arb"].sum()),
            "addiction_count": int(customers_df["label_addiction"].sum()),
        })

        bets_df.to_parquet(ARTIFACTS_DIR / "bets.parquet", index=False)
        customers_df.to_parquet(ARTIFACTS_DIR / "customers.parquet", index=False)

        # ── Feature building ─────────────────────────────────────
        fb = FeatureBuilder()
        X_tabular, labels = fb.build_tabular(customers_df, fit=True)
        X_anomaly = fb.build_anomaly_features(customers_df)
        X_sequences, seq_customer_ids = fb.build_sequences(bets_df, seq_len=50)

        cust_label_map = customers_df.set_index("customer_id")[
            ["label_loss_chase", "label_stake_spike", "label_arb", "label_addiction"]
        ].to_dict("index")
        y_lstm = np.array([
            [cust_label_map[cid]["label_loss_chase"], cust_label_map[cid]["label_stake_spike"],
             cust_label_map[cid]["label_arb"], cust_label_map[cid]["label_addiction"]]
            for cid in seq_customer_ids
        ], dtype=np.float32)

        import joblib
        joblib.dump(fb, ARTIFACTS_DIR / "feature_builder.joblib")

        metrics_all = {}

        # ── XGBoost: Loss Chase ──────────────────────────────────
        with mlflow.start_run(run_name="xgb-loss-chase", nested=True):
            xgb_chase = XGBoostRiskDetector("loss_chase", n_trials=xgb_trials)
            train_m = xgb_chase.train(X_tabular, labels["loss_chase"])

            chase_preds = xgb_chase.predict(X_tabular)
            chase_metrics = compute_metrics(labels["loss_chase"], chase_preds)

            mlflow.log_metrics({
                "aucpr": chase_metrics.aucpr,
                "f2": chase_metrics.f2_score,
                "precision_at_recall_80": chase_metrics.precision_at_recall_80,
                "alert_volume": chase_metrics.alert_volume_per_day,
            })
            mlflow.log_params(xgb_chase.best_params)
            mlflow.xgboost.log_model(xgb_chase.model, "xgb_chase")

            xgb_chase.model.save_model(str(ARTIFACTS_DIR / "xgb_chase.json"))
            metrics_all["xgb_chase"] = {"aucpr": chase_metrics.aucpr, "f2": chase_metrics.f2_score}

        # ── XGBoost: Arbitrage ───────────────────────────────────
        with mlflow.start_run(run_name="xgb-arbitrage", nested=True):
            xgb_arb = XGBoostRiskDetector("arb", n_trials=xgb_trials)
            xgb_arb.train(X_tabular, labels["arb"])

            arb_preds = xgb_arb.predict(X_tabular)
            arb_metrics = compute_metrics(labels["arb"], arb_preds)

            mlflow.log_metrics({"aucpr": arb_metrics.aucpr, "f2": arb_metrics.f2_score})
            mlflow.log_params(xgb_arb.best_params)
            mlflow.xgboost.log_model(xgb_arb.model, "xgb_arb")

            xgb_arb.model.save_model(str(ARTIFACTS_DIR / "xgb_arb.json"))
            metrics_all["xgb_arb"] = {"aucpr": arb_metrics.aucpr, "f2": arb_metrics.f2_score}

        # ── LSTM ─────────────────────────────────────────────────
        with mlflow.start_run(run_name="lstm-multilabel", nested=True):
            lstm_model = LSTMMultiLabelClassifier(input_dim=7, n_labels=4)
            lstm_trainer = LSTMTrainer(lstm_model, lr=1e-3)
            history = lstm_trainer.train_classifier(X_sequences, y_lstm, epochs=lstm_epochs, patience=5)

            for epoch_idx, score in enumerate(history):
                mlflow.log_metric("val_aucpr", score, step=epoch_idx)

            torch.save(lstm_model.state_dict(), ARTIFACTS_DIR / "lstm_classifier.pt")
            mlflow.log_artifact(str(ARTIFACTS_DIR / "lstm_classifier.pt"))

            lstm_model.eval()
            with torch.no_grad():
                lstm_preds = lstm_model(
                    torch.FloatTensor(X_sequences).to(lstm_trainer.device)
                ).cpu().numpy()

            from sklearn.metrics import average_precision_score
            for i, name in enumerate(["loss_chase", "stake_spike", "arb", "addiction"]):
                aucpr = average_precision_score(y_lstm[:, i], lstm_preds[:, i])
                mlflow.log_metric(f"aucpr_{name}", aucpr)
                metrics_all[f"lstm_{name}"] = {"aucpr": round(aucpr, 4)}

        # ── Isolation Forest ─────────────────────────────────────
        with mlflow.start_run(run_name="isolation-forest", nested=True):
            iforest = StakeAnomalyDetector(contamination=0.05, n_estimators=200)
            iforest.fit(X_anomaly)
            iforest.save(str(ARTIFACTS_DIR / "iforest.joblib"))

            anomaly_scores = iforest.score(X_anomaly)
            mlflow.log_metrics({
                "anomaly_mean": float(anomaly_scores.mean()),
                "anomaly_std": float(anomaly_scores.std()),
                "anomaly_above_08": int((anomaly_scores > 0.8).sum()),
            })
            mlflow.log_artifact(str(ARTIFACTS_DIR / "iforest.joblib"))

        # ── Ensemble ─────────────────────────────────────────────
        with mlflow.start_run(run_name="ensemble", nested=True):
            ensemble = EnsembleScorer()

            ensemble_scores = np.array([
                ensemble.score(float(chase_preds[i]), float(arb_preds[i]),
                               lstm_preds[i] if i < len(lstm_preds) else np.zeros(4),
                               float(anomaly_scores[i]))
                for i in range(len(X_tabular))
            ])

            ensemble.fit_calibrator(ensemble_scores, labels["any_risk"])

            calibrated = np.array([
                ensemble.score(float(chase_preds[i]), float(arb_preds[i]),
                               lstm_preds[i] if i < len(lstm_preds) else np.zeros(4),
                               float(anomaly_scores[i]))
                for i in range(len(X_tabular))
            ])

            ens_metrics = compute_metrics(labels["any_risk"], calibrated)
            opt_thresh, opt_f2 = find_optimal_threshold(labels["any_risk"], calibrated)

            mlflow.log_metrics({
                "aucpr": ens_metrics.aucpr,
                "f2": ens_metrics.f2_score,
                "precision_at_recall_80": ens_metrics.precision_at_recall_80,
                "optimal_threshold": opt_thresh,
                "f2_at_threshold": opt_f2,
                "analyst_confirmation_rate": ens_metrics.analyst_confirmation_rate,
            })

            joblib.dump(ensemble, ARTIFACTS_DIR / "ensemble_scorer.joblib")
            mlflow.log_artifact(str(ARTIFACTS_DIR / "ensemble_scorer.joblib"))

            metrics_all["ensemble"] = {
                "aucpr": ens_metrics.aucpr,
                "f2": ens_metrics.f2_score,
                "optimal_threshold": opt_thresh,
            }

        # Log final summary to parent
        mlflow.log_metrics({
            "final_aucpr": ens_metrics.aucpr,
            "final_f2": ens_metrics.f2_score,
        })

        with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
            json.dump(metrics_all, f, indent=2, default=str)
        mlflow.log_artifact(str(ARTIFACTS_DIR / "metrics.json"))

        logger.info("MLflow pipeline complete. Run ID: %s", parent_run.info.run_id)
        return metrics_all


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_mlflow_pipeline()
