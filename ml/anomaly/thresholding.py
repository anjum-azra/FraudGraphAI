"""Threshold selection for normalized anomaly scores without test-set leakage."""

from __future__ import annotations

from typing import Any

import numpy as np

from ml.models.metrics import compute_classification_metrics


def analyze_anomaly_thresholds(
    *,
    train_norm_scores: np.ndarray,
    val_norm_scores: np.ndarray,
    y_val: np.ndarray,
    training_percentiles: tuple[float, ...] = (95.0, 99.0, 99.5, 99.9),
    max_alert_rate_pct: float = 1.0,
    cost_fp: float = 1.0,
    cost_fn: float = 25.0,
) -> dict[str, Any]:
    """Compare training-percentile cutoffs, alert-capacity limits, and validation cost sweep.

    Note: Thresholds are evaluated/selected strictly using Training distributions and
    Validation feedback—NEVER Test labels. Normalized scores are in [0, 100].
    """
    tr_s = np.asarray(train_norm_scores, dtype=np.float64)
    va_s = np.asarray(val_norm_scores, dtype=np.float64)
    y_v = np.asarray(y_val, dtype=np.int8)

    def _eval_cutoff(tau: float, strategy: str) -> dict[str, Any]:
        # Scale tau to [0,1] when calling compute_classification_metrics on scores/100
        m = compute_classification_metrics(
            y_v,
            np.clip(va_s / 100.0, 0.0, 1.0),
            threshold=float(np.clip(tau / 100.0, 0.0, 1.0)),
            cost_fp=cost_fp,
            cost_fn=cost_fn,
        )
        alerts = int(m["predicted_alerts"])
        alert_rate_pct = round(100.0 * alerts / max(len(va_s), 1), 4)
        return {
            "strategy": strategy,
            "threshold_score": round(float(tau), 4),
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "fpr": m["fpr"],
            "predicted_alerts": alerts,
            "alert_rate_pct": alert_rate_pct,
            "missed_fraud": m["missed_fraud"],
            "expected_cost_loss": m["expected_cost_loss"],
        }

    # 1. Pure unsupervised thresholds derived from Training score percentiles
    percentile_strategies: list[dict[str, Any]] = []
    for p in training_percentiles:
        cutoff = float(np.percentile(tr_s, p))
        percentile_strategies.append(_eval_cutoff(cutoff, f"train_p{p:g}"))

    # 2. Investigation capacity / alert-volume target (upper quantile of Validation scores)
    cap_quantile = max(0.0, min(1.0, 1.0 - (max_alert_rate_pct / 100.0)))
    capacity_cutoff = float(np.quantile(va_s, cap_quantile))
    capacity_entry = _eval_cutoff(capacity_cutoff, f"capacity_budget_{max_alert_rate_pct:g}pct")

    # 3. Validation score grid sweep
    grid = np.unique(
        np.round(
            np.concatenate(
                [
                    np.linspace(50.0, 99.5, 45),
                    np.quantile(va_s, np.linspace(0.95, 0.999, 15)) if len(va_s) > 20 else [],
                ]
            ),
            4,
        )
    )
    sweep = [_eval_cutoff(float(t), "grid") for t in grid]

    within_budget = [r for r in sweep if r["alert_rate_pct"] <= max_alert_rate_pct]
    if within_budget:
        chosen = min(within_budget, key=lambda r: (r["expected_cost_loss"], -r["f1_score"]))
        selection_reason = (
            f"Lowest validation expected cost ({cost_fp}*FP + {cost_fn}*FN) "
            f"within {max_alert_rate_pct}% alert capacity budget."
        )
    else:
        chosen = min(sweep, key=lambda r: (r["expected_cost_loss"], -r["f1_score"]))
        selection_reason = (
            f"Lowest validation expected cost ({cost_fp}*FP + {cost_fn}*FN) across sweep."
        )

    best_f1 = max(sweep, key=lambda r: (r["f1_score"], -r["expected_cost_loss"]))

    return {
        "selection_reason": selection_reason,
        "cost_fp": cost_fp,
        "cost_fn": cost_fn,
        "max_alert_rate_pct": max_alert_rate_pct,
        "selected_threshold": float(chosen["threshold_score"]),
        "selected_validation_metrics": chosen,
        "capacity_budget_metrics": capacity_entry,
        "best_f1_metrics": best_f1,
        "training_percentile_strategies": percentile_strategies,
        "sweep": sweep,
    }
