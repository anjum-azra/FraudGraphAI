"""Model definitions, bounded chronological HPO, and artifact serialization."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBClassifier


@dataclass(frozen=True, slots=True)
class TrainedModelOutput:
    """Result of training a single supervised candidate model."""

    model_key: str
    display_name: str
    strategy_note: str
    requires_scaling: bool
    estimator: BaseEstimator
    best_params: dict[str, Any]
    training_duration_seconds: float
    pos_weight_used: float


def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    """Compute negative/positive ratio strictly from training labels."""
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    if pos == 0:
        return 1.0
    return round(float(neg / pos), 4)


def train_candidate_model(
    *,
    model_key: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    use_class_weight: bool = True,
    random_seed: int = 42,
    n_jobs: int = 2,
    cv_splits: int = 3,
    hpo_n_iter: int = 6,
) -> TrainedModelOutput:
    """Train one candidate model with deterministic seed and bounded chronological HPO."""
    t0 = time.perf_counter()
    pos_weight = compute_scale_pos_weight(y_train) if use_class_weight else 1.0
    X_arr = X_train.to_numpy(dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.int8)

    # TimeSeriesSplit may encounter single-class tiny fixtures; cap n_splits safely.
    tscv = TimeSeriesSplit(n_splits=min(cv_splits, max(2, len(y_arr) // 10)))

    if model_key == "dummy":
        est = DummyClassifier(strategy="prior", random_state=random_seed)
        est.fit(X_arr, y_arr)
        return TrainedModelOutput(
            model_key="dummy",
            display_name="Dummy Classifier (Prior Baseline)",
            strategy_note="Predicts training fraud prevalence",
            requires_scaling=False,
            estimator=est,
            best_params={"strategy": "prior"},
            training_duration_seconds=round(time.perf_counter() - t0, 3),
            pos_weight_used=1.0,
        )

    if model_key == "logistic_regression":
        cw = "balanced" if use_class_weight else None
        base = LogisticRegression(
            class_weight=cw,
            max_iter=600,
            solver="lbfgs",
            random_state=random_seed,
        )
        param_dist: dict[str, Any] = {"C": [0.01, 0.1, 1.0, 5.0]}
        search = RandomizedSearchCV(
            base,
            param_distributions=param_dist,
            n_iter=min(hpo_n_iter, 4),
            scoring="average_precision",
            cv=tscv,
            random_state=random_seed,
            n_jobs=1,
            error_score=0.0,
        )
        search.fit(X_arr, y_arr)
        return TrainedModelOutput(
            model_key="logistic_regression",
            display_name="Logistic Regression"
            + (" (Balanced)" if use_class_weight else " (Unweighted)"),
            strategy_note="class_weight='balanced'" if use_class_weight else "original_imbalanced",
            requires_scaling=True,
            estimator=search.best_estimator_,
            best_params=dict(search.best_params_),
            training_duration_seconds=round(time.perf_counter() - t0, 3),
            pos_weight_used=pos_weight,
        )

    if model_key == "random_forest":
        cw_rf = "balanced_subsample" if use_class_weight else None
        base_rf = RandomForestClassifier(
            class_weight=cw_rf,
            max_samples=0.4,
            max_features="sqrt",
            n_jobs=n_jobs,
            random_state=random_seed,
        )
        rf_params: dict[str, Any] = {
            "n_estimators": [60, 90],
            "max_depth": [8, 12],
            "min_samples_leaf": [5, 10],
        }
        search_rf = RandomizedSearchCV(
            base_rf,
            param_distributions=rf_params,
            n_iter=min(hpo_n_iter, 6),
            scoring="average_precision",
            cv=tscv,
            random_state=random_seed,
            n_jobs=1,
            error_score=0.0,
        )
        search_rf.fit(X_arr, y_arr)
        return TrainedModelOutput(
            model_key="random_forest",
            display_name="Random Forest" + (" (Balanced)" if use_class_weight else " (Unweighted)"),
            strategy_note="class_weight='balanced_subsample'"
            if use_class_weight
            else "original_imbalanced",
            requires_scaling=False,
            estimator=search_rf.best_estimator_,
            best_params=dict(search_rf.best_params_),
            training_duration_seconds=round(time.perf_counter() - t0, 3),
            pos_weight_used=pos_weight,
        )

    if model_key == "xgboost":
        base_xgb = XGBClassifier(
            scale_pos_weight=pos_weight,
            tree_method="hist",
            device="cpu",
            eval_metric="aucpr",
            n_jobs=n_jobs,
            random_state=random_seed,
        )
        xgb_params: dict[str, Any] = {
            "n_estimators": [100, 160],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0],
        }
        search_xgb = RandomizedSearchCV(
            base_xgb,
            param_distributions=xgb_params,
            n_iter=min(hpo_n_iter, 6),
            scoring="average_precision",
            cv=tscv,
            random_state=random_seed,
            n_jobs=1,
            error_score=0.0,
        )
        search_xgb.fit(X_arr, y_arr)
        return TrainedModelOutput(
            model_key="xgboost",
            display_name="XGBoost" + (" (Weighted)" if use_class_weight else " (Unweighted)"),
            strategy_note=f"scale_pos_weight={pos_weight}"
            if use_class_weight
            else "original_imbalanced",
            requires_scaling=False,
            estimator=search_xgb.best_estimator_,
            best_params=dict(search_xgb.best_params_),
            training_duration_seconds=round(time.perf_counter() - t0, 3),
            pos_weight_used=pos_weight,
        )

    if model_key == "lightgbm":
        base_lgb = LGBMClassifier(
            scale_pos_weight=pos_weight,
            n_jobs=n_jobs,
            random_state=random_seed,
            verbosity=-1,
        )
        lgb_params: dict[str, Any] = {
            "n_estimators": [100, 160],
            "num_leaves": [31, 63],
            "learning_rate": [0.05, 0.1],
            "min_child_samples": [20, 50],
        }
        search_lgb = RandomizedSearchCV(
            base_lgb,
            param_distributions=lgb_params,
            n_iter=min(hpo_n_iter, 6),
            scoring="average_precision",
            cv=tscv,
            random_state=random_seed,
            n_jobs=1,
            error_score=0.0,
        )
        search_lgb.fit(X_arr, y_arr)
        return TrainedModelOutput(
            model_key="lightgbm",
            display_name="LightGBM" + (" (Weighted)" if use_class_weight else " (Unweighted)"),
            strategy_note=f"scale_pos_weight={pos_weight}"
            if use_class_weight
            else "original_imbalanced",
            requires_scaling=False,
            estimator=search_lgb.best_estimator_,
            best_params=dict(search_lgb.best_params_),
            training_duration_seconds=round(time.perf_counter() - t0, 3),
            pos_weight_used=pos_weight,
        )

    raise ValueError(f"Unsupported model_key '{model_key}'.")


def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def save_model_artifact(
    *,
    model_id: str,
    estimator: BaseEstimator,
    models_dir: str | Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Serialize model via joblib, compute SHA-256 checksum, and write metadata.json."""
    target_dir = Path(models_dir) / model_id
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / "model.joblib"
    joblib.dump(estimator, model_path)

    checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()
    size_mb = round(model_path.stat().st_size / (1024 * 1024), 4)

    full_meta = {
        **metadata,
        "model_id": model_id,
        "artifact_path": str(model_path),
        "artifact_sha256": checksum,
        "artifact_size_mb": size_mb,
        "dependency_versions": {
            "scikit-learn": _pkg_ver("scikit-learn"),
            "xgboost": _pkg_ver("xgboost"),
            "lightgbm": _pkg_ver("lightgbm"),
            "numpy": _pkg_ver("numpy"),
            "pandas": _pkg_ver("pandas"),
        },
        "saved_at_utc": datetime.now(UTC).isoformat(),
    }
    meta_path = target_dir / "metadata.json"
    meta_path.write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
    return full_meta
