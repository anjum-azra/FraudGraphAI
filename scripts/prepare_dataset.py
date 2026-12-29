"""Prepare PaySim dataset: ingest, validate, preprocess, and split chronologically."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.data.ingestion import ProfileType, ingest_paysim_csv  # noqa: E402
from ml.data.preprocessing import (  # noqa: E402
    preprocess_paysim_dataframe,
    save_processed_dataset_and_manifest,
)
from ml.data.schema import load_data_config  # noqa: E402
from ml.data.splitting import split_chronologically_by_step  # noqa: E402
from ml.data.validation import save_quality_reports, validate_paysim_dataframe  # noqa: E402


def run_prepare(
    *,
    config_path: str | Path = "configs/data.yaml",
    profile: ProfileType = "lightweight",
    csv_override: str | Path | None = None,
    drop_exact_duplicates: bool = False,
) -> dict[str, object]:
    """Execute ingestion, validation, preprocessing, and chronological splitting."""
    cfg = load_data_config(config_path)
    ds_cfg = cfg["dataset"]
    paths = cfg["paths"]
    prof_cfg = cfg["profiles"][profile]
    split_cfg = cfg["splitting"]

    csv_path = (
        Path(csv_override) if csv_override else Path(paths["raw_dir"]) / ds_cfg["expected_filename"]
    )

    ingestion_res = ingest_paysim_csv(
        csv_path=csv_path,
        interim_dir=paths["interim_dir"],
        metadata_dir=paths["metadata_dir"],
        profile=profile,
        chunk_size=int(prof_cfg["chunk_size"]),
        max_rows=prof_cfg["max_rows"],
        disclosure=str(ds_cfg["disclosure"]),
    )

    df = pd.read_parquet(ingestion_res.interim_parquet_path, engine="pyarrow")
    quality_report = validate_paysim_dataframe(
        df,
        dataset_label=f"PaySim ({profile})",
        balance_tolerance=float(cfg["validation"]["balance_inconsistency_tolerance"]),
    )
    quality_json, quality_md = save_quality_reports(quality_report, paths["data_quality_dir"])

    cleaned_df, prep_summary = preprocess_paysim_dataframe(
        df, drop_exact_duplicates=drop_exact_duplicates
    )
    processed_path, manifest_path = save_processed_dataset_and_manifest(
        cleaned_df,
        processed_dir=paths["processed_dir"],
        metadata_dir=paths["metadata_dir"],
        preprocessing_summary=prep_summary,
    )

    split_manifest = split_chronologically_by_step(
        cleaned_df,
        output_dir=paths["processed_dir"],
        metadata_dir=paths["metadata_dir"],
        dataset_version=f"{ds_cfg['name']}-{profile}",
        source_sha256=ingestion_res.source_sha256,
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        step_col=str(split_cfg["step_column"]),
        target_col=str(split_cfg["target_column"]),
        min_fraud_per_split=int(split_cfg["min_fraud_per_split"]),
    )

    return {
        "ingestion": ingestion_res.metadata_path,
        "quality_json": str(quality_json),
        "quality_md": str(quality_md),
        "processed_parquet": str(processed_path),
        "feature_manifest": str(manifest_path),
        "split_manifest": split_manifest,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for dataset preparation."""
    parser = argparse.ArgumentParser(description="Ingest, validate, and split PaySim dataset.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data config YAML")
    parser.add_argument(
        "--profile",
        choices=["lightweight", "full"],
        default="lightweight",
        help="Execution profile",
    )
    parser.add_argument("--csv", default=None, help="Optional override path to PaySim CSV")
    parser.add_argument(
        "--drop-exact-duplicates",
        action="store_true",
        help="Drop exact duplicate rows after inspection (default: keep intact)",
    )
    args = parser.parse_args(argv)

    result = run_prepare(
        config_path=args.config,
        profile=args.profile,
        csv_override=args.csv,
        drop_exact_duplicates=args.drop_exact_duplicates,
    )
    print(json.dumps({"status": "ok", "artifacts": result}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
