"""
XGBoost-based detectors for loss chasing and arbitrage patterns.
Production-ready with SHAP explanations and ONNX export.
"""

import numpy as np
import xgboost as xgb
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, fbeta_score
from typing import Any


class XGBoostRiskDetector:
    """Binary classifier for tabular risk detection (loss chasing / arbitrage)."""

    def __init__(self, target_name: str, n_trials: int = 50):
        self.target_name = target_name
        self.n_trials = n_trials
        self.model: xgb.XGBClassifier | None = None
        self.best_params: dict[str, Any] = {}

    def _objective(self, trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "scale_pos_weight": float(np.sum(y == 0)) / max(np.sum(y == 1), 1),
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "random_state": 42,
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = []

        for train_idx, val_idx in cv.split(X, y):
            clf = xgb.XGBClassifier(**params, early_stopping_rounds=30)
            clf.fit(
                X[train_idx], y[train_idx],
                eval_set=[(X[val_idx], y[val_idx])],
                verbose=False,
            )
            preds = clf.predict_proba(X[val_idx])[:, 1]
            scores.append(average_precision_score(y[val_idx], preds))

        return float(np.mean(scores))

    def train(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Run Optuna HPO and train final model on full data."""
        study = optuna.create_study(direction="maximize", study_name=self.target_name)
        study.optimize(lambda t: self._objective(t, X, y), n_trials=self.n_trials)

        self.best_params = study.best_params
        self.best_params["scale_pos_weight"] = float(np.sum(y == 0)) / max(np.sum(y == 1), 1)
        self.best_params["eval_metric"] = "aucpr"
        self.best_params["tree_method"] = "hist"
        self.best_params["random_state"] = 42

        self.model = xgb.XGBClassifier(**self.best_params)
        self.model.fit(X, y)

        preds = self.model.predict_proba(X)[:, 1]
        return {
            "aucpr": average_precision_score(y, preds),
            "f2": fbeta_score(y, (preds >= 0.5).astype(int), beta=2),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return probability scores."""
        assert self.model is not None, "Model not trained"
        return self.model.predict_proba(X)[:, 1]

    def explain(self, X: np.ndarray) -> np.ndarray:
        """Return SHAP values for audit trail."""
        import shap
        explainer = shap.TreeExplainer(self.model)
        return explainer.shap_values(X)

    def export_onnx(self, path: str, n_features: int) -> None:
        """Export to ONNX for low-latency serving."""
        from onnxmltools import convert_xgboost
        from onnxmltools.convert.common.data_types import FloatTensorType

        initial_type = [("input", FloatTensorType([None, n_features]))]
        onnx_model = convert_xgboost(self.model, initial_types=initial_type)

        with open(path, "wb") as f:
            f.write(onnx_model.SerializeToString())
