"""Leakage-safe dataset loader for Module 3 versioned feature matrices and metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ml.features.preprocessing import FeaturePreprocessor

FORBIDDEN_INPUT_COLUMNS = frozenset(
    {
        "isFraud",
        "isFlaggedFraud",
        "newbalanceOrig",
        "newbalanceDest",
        "nameOrig",
        "nameDest",
        "tx_id",
    }
)


@dataclass(frozen=True, slots=True)
class LoadedFeatureSplits:
    """Container holding separated features, targets, metadata, and provenance."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    meta_train: pd.DataFrame
    X_val: pd.DataFrame
    y_val: np.ndarray
    meta_val: pd.DataFrame
    X_test: pd.DataFrame
    y_test: np.ndarray
    meta_test: pd.DataFrame
    feature_manifest: dict[str, Any]
    feature_registry: dict[str, Any]
    unscaled_X_train: pd.DataFrame | None = None
    unscaled_X_val: pd.DataFrame | None = None
    unscaled_X_test: pd.DataFrame | None = None


def load_model_config(config_path: str | Path = "configs/models.yaml") -> dict[str, Any]:
    """Load Module 4 model training YAML configuration."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid model config in {path}")
    return data


def _resolve_path(raw_path: str | Path, root: Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else root / p


def _assert_no_forbidden_columns(df: pd.DataFrame, split_name: str) -> None:
    leaked = FORBIDDEN_INPUT_COLUMNS.intersection(df.columns)
    if leaked:
        raise ValueError(f"Forbidden leakage columns detected in {split_name}: {sorted(leaked)}")


def _unscale_features(
    scaled_df: pd.DataFrame,
    preprocessor: FeaturePreprocessor,
) -> pd.DataFrame:
    """Invert StandardScaler on numeric columns so tree models/error analysis see raw units."""
    if preprocessor.scaler is None or preprocessor.feature_names_out is None:
        return scaled_df.copy()
    non_ohe_cols = [c for c in preprocessor.numeric_columns if not c.startswith("type_")]
    ohe_cols = [c for c in scaled_df.columns if c.startswith("type_")]
    unscaled_num = preprocessor.scaler.inverse_transform(
        scaled_df[non_ohe_cols].to_numpy(dtype=np.float64)
    )
    out = pd.DataFrame(unscaled_num, columns=non_ohe_cols, index=scaled_df.index)
    for col in ohe_cols:
        out[col] = scaled_df[col].to_numpy(dtype=np.float64)
    return out[list(scaled_df.columns)]


def load_feature_splits(
    *,
    feature_manifest_path: str | Path = "data/processed/features/v1/feature_manifest.json",
    feature_registry_path: str | Path = "data/processed/features/v1/feature_registry.json",
    preprocessing_path: str | Path = "artifacts/preprocessing/preprocessing_pipeline.joblib",
    root_dir: str | Path = ".",
    include_unscaled: bool = True,
) -> LoadedFeatureSplits:
    """Load chronological train/validation/test feature matrices and metadata cleanly."""
    root = Path(root_dir)
    manifest_p = _resolve_path(feature_manifest_path, root)
    registry_p = _resolve_path(feature_registry_path, root)
    if not manifest_p.exists():
        raise FileNotFoundError(
            f"Feature manifest not found at '{manifest_p}'. Run Module 3 first."
        )

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    registry = json.loads(registry_p.read_text(encoding="utf-8"))
    paths = manifest["paths"]

    X_train = pd.read_parquet(_resolve_path(paths["train_features"], root), engine="pyarrow")
    X_val = pd.read_parquet(_resolve_path(paths["validation_features"], root), engine="pyarrow")
    X_test = pd.read_parquet(_resolve_path(paths["test_features"], root), engine="pyarrow")

    meta_train = pd.read_parquet(_resolve_path(paths["train_metadata"], root), engine="pyarrow")
    meta_val = pd.read_parquet(_resolve_path(paths["validation_metadata"], root), engine="pyarrow")
    meta_test = pd.read_parquet(_resolve_path(paths["test_metadata"], root), engine="pyarrow")

    for name, df in (("train", X_train), ("validation", X_val), ("test", X_test)):
        _assert_no_forbidden_columns(df, name)

    if list(X_train.columns) != list(X_val.columns) or list(X_train.columns) != list(
        X_test.columns
    ):
        raise ValueError("Feature column mismatch across train, validation, and test partitions.")

    # Verify chronological ordering from metadata
    if not meta_train.empty and not meta_val.empty and not meta_test.empty:
        if int(meta_train["step"].max()) >= int(meta_val["step"].min()):
            raise ValueError("Chronological violation: train overlaps validation steps.")
        if int(meta_val["step"].max()) >= int(meta_test["step"].min()):
            raise ValueError("Chronological violation: validation overlaps test steps.")

    unscaled_train = unscaled_val = unscaled_test = None
    prep_p = _resolve_path(preprocessing_path, root)
    if include_unscaled and prep_p.exists():
        prep = FeaturePreprocessor.load(prep_p)
        unscaled_train = _unscale_features(X_train, prep)
        unscaled_val = _unscale_features(X_val, prep)
        unscaled_test = _unscale_features(X_test, prep)

    return LoadedFeatureSplits(
        X_train=X_train,
        y_train=meta_train["isFraud"].to_numpy(dtype=np.int8),
        meta_train=meta_train,
        X_val=X_val,
        y_val=meta_val["isFraud"].to_numpy(dtype=np.int8),
        meta_val=meta_val,
        X_test=X_test,
        y_test=meta_test["isFraud"].to_numpy(dtype=np.int8),
        meta_test=meta_test,
        feature_manifest=manifest,
        feature_registry=registry,
        unscaled_X_train=unscaled_train,
        unscaled_X_val=unscaled_val,
        unscaled_X_test=unscaled_test,
    )


def get_group_columns(feature_registry: dict[str, Any], group_name: str) -> list[str]:
    """Resolve ordered feature column names for an ablation group."""
    groups = feature_registry.get("groups", {})
    if group_name not in groups:
        raise KeyError(f"Unknown feature group '{group_name}'.")
    cols = list(groups[group_name]["features"])
    if not cols:
        raise ValueError(f"Feature group '{group_name}' is empty or reserved.")
    return cols
