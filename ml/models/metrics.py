"""Evaluation metrics, confusion matrix breakdown, and curve sampling for imbalanced fraud."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
    cost_fp: float = 1.0,
    cost_fn: float = 25.0,
) -> dict[str, Any]:
    """Compute imbalance-aware classification, ranking, calibration, and cost metrics.

    Note: `pr_auc` uses `sklearn.metrics.average_precision_score` (step-wise precision-recall
    area), which avoids optimistic linear interpolation on rare positive classes.
    """
    y_t = np.asarray(y_true, dtype=np.int8)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (y_p >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    total_pos = int(tp + fn)
    total_neg = int(tn + fp)

    has_both_classes = len(np.unique(y_t)) >= 2
    pr_auc = float(average_precision_score(y_t, y_p)) if total_pos > 0 else 0.0
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both_classes else 0.0

    precision = float(precision_score(y_t, y_pred, zero_division=0))
    recall = float(recall_score(y_t, y_pred, zero_division=0))
    f1 = float(f1_score(y_t, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_t, y_pred))
    bal_acc = float(balanced_accuracy_score(y_t, y_pred)) if has_both_classes else accuracy
    fpr = float(fp / total_neg) if total_neg > 0 else 0.0
    fnr = float(fn / total_pos) if total_pos > 0 else 0.0
    brier = float(brier_score_loss(y_t, y_p))
    cost_loss = float(cost_fp * fp + cost_fn * fn)

    return {
        "threshold": round(float(threshold), 6),
        "pr_auc": round(pr_auc, 6),
        "pr_auc_definition": "sklearn.metrics.average_precision_score",
        "roc_auc": round(roc_auc, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "accuracy": round(accuracy, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "brier_score": round(brier, 6),
        "expected_cost_loss": round(cost_loss, 2),
        "cost_fp": cost_fp,
        "cost_fn": cost_fn,
        "predicted_alerts": int(tp + fp),
        "missed_fraud": int(fn),
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        },
    }


def sample_pr_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    max_points: int = 100,
) -> dict[str, list[dict[str, float]]]:
    """Compute downsampled Precision-Recall and ROC curve coordinates for JSON/UI rendering."""
    y_t = np.asarray(y_true, dtype=np.int8)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(np.unique(y_t)) < 2:
        return {"pr_curve": [], "roc_curve": []}

    prec, rec, _ = precision_recall_curve(y_t, y_p)
    fpr, tpr, _ = roc_curve(y_t, y_p)

    def _downsample(
        xs: np.ndarray, ys: np.ndarray, x_key: str, y_key: str
    ) -> list[dict[str, float]]:
        n = len(xs)
        if n <= max_points:
            idx = np.arange(n)
        else:
            idx = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
        return [{x_key: round(float(xs[i]), 5), y_key: round(float(ys[i]), 5)} for i in idx]

    return {
        "pr_curve": _downsample(rec, prec, "recall", "precision"),
        "roc_curve": _downsample(fpr, tpr, "fpr", "tpr"),
    }
