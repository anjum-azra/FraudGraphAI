"""Non-destructive preprocessing and feature-manifest persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ml.data.schema import (
    MODEL_ELIGIBLE_BASE_COLUMNS,
    PAYSIM_COLUMNS,
    PAYSIM_CSV_DTYPES,
    get_feature_manifest,
)


def preprocess_paysim_dataframe(
    df: pd.DataFrame,
    *,
    drop_exact_duplicates: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Enforce canonical dtypes, stable chronological step order, and optionally deduplicate."""
    cleaned = df[list(PAYSIM_COLUMNS)].copy()

    for col in ("type", "nameOrig", "nameDest"):
        cleaned[col] = cleaned[col].astype("string").str.strip()

    for col, dtype_str in PAYSIM_CSV_DTYPES.items():
        cleaned[col] = cleaned[col].astype(dtype_str)

    exact_dups = int(cleaned.duplicated().sum())
    dropped_dups = 0
    if drop_exact_duplicates and exact_dups > 0:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        dropped_dups = before - len(cleaned)

    # Sort stably by simulated hour `step`; do NOT claim causal order within identical step
    cleaned = cleaned.sort_values(by="step", kind="mergesort").reset_index(drop=True)

    summary = {
        "rows_output": int(len(cleaned)),
        "exact_duplicates_detected": exact_dups,
        "exact_duplicates_removed": dropped_dups,
        "outliers_removed": 0,
        "within_step_ordering_policy": (
            "Stable mergesort on `step`; transactions sharing the same `step` do not assume "
            "sub-hourly causal precedence."
        ),
        "model_eligible_base_columns": list(MODEL_ELIGIBLE_BASE_COLUMNS),
    }
    return cleaned, summary


def save_processed_dataset_and_manifest(
    df: pd.DataFrame,
    *,
    processed_dir: str | Path,
    metadata_dir: str | Path,
    preprocessing_summary: dict[str, Any],
) -> tuple[Path, Path]:
    """Save full processed Parquet (with excluded cols preserved for EDA) and feature manifest."""
    proc_dir = Path(processed_dir)
    meta_dir = Path(metadata_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    processed_path = proc_dir / "paysim_processed.parquet"
    df.to_parquet(processed_path, index=False, engine="pyarrow")

    manifest = get_feature_manifest()
    manifest["preprocessing_summary"] = preprocessing_summary
    manifest_path = meta_dir / "feature_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return processed_path, manifest_path
