"""Probability calibration and reliability curve analysis (strictly no test fitting)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold


def evaluate_calibration_methods(
    base_estimator: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[dict[str, Any], dict[str, BaseEstimator]]:
    """Compare uncalibrated, sigmoid, and isotonic calibration fitted ONLY on training folds."""
    y_tr = np.asarray(y_train, dtype=np.int8)
    y_v = np.asarray(y_val, dtype=np.int8)
    n_pos = int((y_tr == 1).sum())
    n_splits = max(2, min(3, n_pos))

    fitted_models: dict[str, BaseEstimator] = {}
    results: dict[str, Any] = {}

    # 1. Uncalibrated (already fitted base_estimator)
    fitted_models["uncalibrated"] = base_estimator

    # 2. Sigmoid & Isotonic fitted via StratifiedKFold strictly inside Training data
    if n_pos >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=False)
        for method in ("sigmoid", "isotonic"):
            cal = CalibratedClassifierCV(
                estimator=clone(base_estimator),
                method=method,
                cv=cv,
            )
            cal.fit(X_train, y_tr)
            fitted_models[method] = cal

    best_method = "uncalibrated"
    best_brier = float("inf")

    for method, est in fitted_models.items():
        probs = np.clip(est.predict_proba(X_val)[:, 1], 0.0, 1.0)
        brier = float(brier_score_loss(y_v, probs))
        prob_true, prob_pred = calibration_curve(y_v, probs, n_bins=n_bins, strategy="quantile")
        ece = float(np.mean(np.abs(prob_true - prob_pred))) if len(prob_true) > 0 else 0.0
        results[method] = {
            "brier_score": round(brier, 6),
            "mean_abs_calibration_error": round(ece, 6),
            "mean_predicted_prob": round(float(probs.mean()), 6),
            "observed_positive_rate": round(float(y_v.mean()), 6),
            "reliability_bins": [
                {"mean_predicted": round(float(p), 5), "fraction_positive": round(float(t), 5)}
                for t, p in zip(prob_true, prob_pred, strict=True)
            ],
        }
        if brier < best_brier:
            best_brier = brier
            best_method = method

    report = {
        "best_method": best_method,
        "selection_criterion": (
            "Lowest validation Brier score (fitted strictly inside training CV folds)."
        ),
        "methods": results,
        "note": (
            "Class weighting shifts raw predicted probabilities upward relative to base rate; "
            "PaySim probabilities reflect simulated risk rather than real-world banking prevalence."
        ),
    }
    return report, fitted_models
