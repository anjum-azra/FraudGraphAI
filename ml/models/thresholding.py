"""Validation-only decision threshold optimization under explicit FP/FN cost trade-offs."""

from __future__ import annotations

from typing import Any

import numpy as np

from ml.models.metrics import compute_classification_metrics


def optimize_decision_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    *,
    cost_fp: float = 1.0,
    cost_fn: float = 25.0,
    grid_steps: int = 99,
) -> dict[str, Any]:
    """Sweep thresholds strictly on Validation predictions to select optimal cost/F1 cutoff."""
    y_v = np.asarray(y_val, dtype=np.int8)
    p_v = np.clip(np.asarray(val_probs, dtype=np.float64), 0.0, 1.0)

    # Combine uniform grid with high-resolution upper-tail thresholds for rare positive rates
    uniform_grid = np.linspace(0.01, 0.99, grid_steps)
    quantiles = np.quantile(p_v, np.linspace(0.90, 0.9995, 25)) if len(p_v) > 20 else np.array([])
    candidates = np.unique(
        np.round(np.clip(np.concatenate([uniform_grid, quantiles, [0.5]]), 1e-4, 0.9999), 5)
    )

    sweep: list[dict[str, Any]] = []
    for tau in candidates:
        m = compute_classification_metrics(
            y_v, p_v, threshold=float(tau), cost_fp=cost_fp, cost_fn=cost_fn
        )
        sweep.append(
            {
                "threshold": float(tau),
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "fpr": m["fpr"],
                "predicted_alerts": m["predicted_alerts"],
                "missed_fraud": m["missed_fraud"],
                "expected_cost_loss": m["expected_cost_loss"],
            }
        )

    # Select threshold minimizing expected cost; tie-break by highest F1 score
    best_cost = min(sweep, key=lambda r: (r["expected_cost_loss"], -r["f1_score"]))
    best_f1 = max(sweep, key=lambda r: (r["f1_score"], -r["expected_cost_loss"]))
    default_05 = next(
        (r for r in sweep if abs(r["threshold"] - 0.5) < 1e-6), sweep[len(sweep) // 2]
    )

    return {
        "selection_policy": (
            f"Minimize expected cost ({cost_fp} * FP + {cost_fn} * FN) on validation split."
        ),
        "cost_fp": cost_fp,
        "cost_fn": cost_fn,
        "selected_threshold": float(best_cost["threshold"]),
        "selected_validation_metrics": best_cost,
        "best_f1_threshold": float(best_f1["threshold"]),
        "best_f1_validation_metrics": best_f1,
        "default_05_validation_metrics": default_05,
        "sweep": sweep,
    }
