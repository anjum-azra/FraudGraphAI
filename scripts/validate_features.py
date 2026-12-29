"""CLI script to verify generated feature schemas, excluded columns, and zero NaN/inf."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

FORBIDDEN_FEATURE_COLUMNS = {
    "isFraud",
    "isFlaggedFraud",
    "newbalanceOrig",
    "newbalanceDest",
    "nameOrig",
    "nameDest",
    "tx_id",
}


def validate_generated_features(manifest_path: str | Path) -> dict[str, object]:
    """Verify schema consistency, excluded columns, and finite numeric values across splits."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    expected_cols = list(manifest["feature_names_ordered"])
    paths = manifest["paths"]

    results: dict[str, object] = {"manifest": str(manifest_path), "splits": {}}
    for split_key in ("train_features", "validation_features", "test_features"):
        df = pd.read_parquet(paths[split_key], engine="pyarrow")
        actual_cols = list(df.columns)
        if actual_cols != expected_cols:
            raise AssertionError(f"Column mismatch in {split_key}")
        forbidden = FORBIDDEN_FEATURE_COLUMNS.intersection(actual_cols)
        if forbidden:
            raise AssertionError(f"Forbidden leakage columns present in {split_key}: {forbidden}")
        if df.isna().any().any():
            raise AssertionError(f"NaN values detected in {split_key}")
        arr = df.to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise AssertionError(f"Infinite values detected in {split_key}")
        results["splits"][split_key] = {  # type: ignore[index]
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "finite": True,
        }
    return results


def main(argv: list[str] | None = None) -> int:
    """Validate generated feature Parquet artifacts."""
    parser = argparse.ArgumentParser(description="Validate generated Module 3 feature matrices.")
    parser.add_argument(
        "--manifest",
        default="data/processed/features/v1/feature_manifest.json",
        help="Path to feature_manifest.json",
    )
    args = parser.parse_args(argv)
    summary = validate_generated_features(args.manifest)
    print(json.dumps({"status": "valid", **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
