"""
Evaluation metrics suite for the betting risk detection system.
Focused on imbalanced classification with operational constraints.
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    fbeta_score,
    roc_auc_score,
    confusion_matrix,
)
from dataclasses import dataclass


@dataclass
class ModelMetrics:
    aucpr: float
    auroc: float
    f2_score: float
    precision_at_recall_80: float
    recall_at_precision_50: float
    alert_volume_per_day: float
    analyst_confirmation_rate: float


def precision_at_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float) -> float:
    """Find precision at a given recall level."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    # recall is sorted descending in sklearn
    valid = recall >= target_recall
    if not valid.any():
        return 0.0
    return float(precision[valid][-1])


def recall_at_precision(y_true: np.ndarray, y_score: np.ndarray, target_precision: float) -> float:
    """Find recall at a given precision level."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    valid = precision >= target_precision
    if not valid.any():
        return 0.0
    return float(recall[valid][0])


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    daily_bet_volume: int = 100_000,
    analyst_capacity: int = 200,
) -> ModelMetrics:
    """Compute full metrics suite for a single detection target."""
    y_pred = (y_score >= 0.5).astype(int)

    aucpr = average_precision_score(y_true, y_score)
    auroc = roc_auc_score(y_true, y_score)
    f2 = fbeta_score(y_true, y_pred, beta=2)
    p_at_r80 = precision_at_recall(y_true, y_score, 0.8)
    r_at_p50 = recall_at_precision(y_true, y_score, 0.5)

    # Operational: estimate daily alert volume at current threshold
    alert_rate = y_pred.mean()
    alert_volume = alert_rate * daily_bet_volume

    # Estimate analyst confirmation rate
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    confirmation_rate = tp / max(tp + fp, 1)

    return ModelMetrics(
        aucpr=aucpr,
        auroc=auroc,
        f2_score=f2,
        precision_at_recall_80=p_at_r80,
        recall_at_precision_50=r_at_p50,
        alert_volume_per_day=alert_volume,
        analyst_confirmation_rate=confirmation_rate,
    )


def find_optimal_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    max_daily_alerts: int = 200,
    daily_bet_volume: int = 100_000,
) -> tuple[float, float]:
    """
    Find threshold that maximizes F2 while keeping alert volume
    within analyst capacity.
    """
    best_threshold, best_f2 = 0.5, 0.0

    for threshold in np.arange(0.1, 0.95, 0.01):
        y_pred = (y_score >= threshold).astype(int)
        alert_rate = y_pred.mean()
        estimated_alerts = alert_rate * daily_bet_volume

        if estimated_alerts > max_daily_alerts:
            continue

        f2 = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
        if f2 > best_f2:
            best_f2 = f2
            best_threshold = threshold

    return best_threshold, best_f2
