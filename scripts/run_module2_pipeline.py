"""Single reproducible entrypoint executing the full Module 2 pipeline end-to-end."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.analysis.eda import run_full_eda  # noqa: E402
from ml.data.ingestion import DatasetNotFoundError, ProfileType, ingest_paysim_csv  # noqa: E402
from ml.data.preprocessing import (  # noqa: E402
    preprocess_paysim_dataframe,
    save_processed_dataset_and_manifest,
)
from ml.data.schema import load_data_config  # noqa: E402
from ml.data.splitting import split_chronologically_by_step  # noqa: E402
from ml.data.validation import save_quality_reports, validate_paysim_dataframe  # noqa: E402


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def run_module2_pipeline(
    *,
    config_path: str | Path = "configs/data.yaml",
    profile: ProfileType = "lightweight",
    csv_override: str | Path | None = None,
) -> dict[str, object]:
    """Execute steps 1–10 of the Module 2 pipeline and persist provenance run log."""
    t0 = time.perf_counter()
    cfg = load_data_config(config_path)
    ds_cfg = cfg["dataset"]
    paths = cfg["paths"]
    prof_cfg = cfg["profiles"][profile]
    split_cfg = cfg["splitting"]

    csv_path = (
        Path(csv_override) if csv_override else Path(paths["raw_dir"]) / ds_cfg["expected_filename"]
    )

    # 1–2. Locate dataset & ingest with checksum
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

    # 3. Validate quality
    quality_report = validate_paysim_dataframe(
        df,
        dataset_label=f"PaySim ({profile})",
        balance_tolerance=float(cfg["validation"]["balance_inconsistency_tolerance"]),
    )
    quality_json, quality_md = save_quality_reports(quality_report, paths["data_quality_dir"])

    # 4. Preprocess & feature manifest
    cleaned_df, prep_summary = preprocess_paysim_dataframe(df, drop_exact_duplicates=False)
    processed_path, manifest_path = save_processed_dataset_and_manifest(
        cleaned_df,
        processed_dir=paths["processed_dir"],
        metadata_dir=paths["metadata_dir"],
        preprocessing_summary=prep_summary,
    )

    # 5. Chronological splits (complete step groups)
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

    # 6–7. Detailed development EDA on training split + full dataset overview & 15 visualizations
    eda_summary = run_full_eda(
        cleaned_df,
        eda_dir=paths["eda_dir"],
        figures_dir=paths["figures_dir"],
        split_manifest=split_manifest,
        graph_max_edges=int(prof_cfg["graph_max_edges"]),
        graph_max_steps=prof_cfg["graph_max_steps"],
        dataset_label=f"PaySim ({profile}, Simulated)",
    )

    # Also compute training-partition-specific EDA summary for development rigor
    train_df = pd.read_parquet(
        split_manifest["partitions"]["train"]["output_path"], engine="pyarrow"
    )
    train_eda_dir = Path(paths["eda_dir"]) / "train_partition"
    train_eda_dir.mkdir(parents=True, exist_ok=True)
    from ml.analysis.eda import compute_eda_summary  # noqa: E402

    train_eda = compute_eda_summary(
        train_df, split_manifest=split_manifest, dataset_label=f"PaySim ({profile} - Train Split)"
    )
    (train_eda_dir / "train_eda_summary.json").write_text(
        json.dumps(train_eda, indent=2), encoding="utf-8"
    )

    duration = round(time.perf_counter() - t0, 3)

    run_record = {
        "pipeline": "module_2_dataset_prep_and_eda",
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "duration_seconds": duration,
        "python_version": platform.python_version(),
        "dependency_versions": {
            "pandas": _pkg_version("pandas"),
            "numpy": _pkg_version("numpy"),
            "pyarrow": _pkg_version("pyarrow"),
            "scipy": _pkg_version("scipy"),
            "matplotlib": _pkg_version("matplotlib"),
            "seaborn": _pkg_version("seaborn"),
            "networkx": _pkg_version("networkx"),
        },
        "dataset_checksum_sha256": ingestion_res.source_sha256,
        "profile": profile,
        "sampling_method": ingestion_res.sampling_method,
        "config": cfg,
        "outputs": {
            "interim_parquet": ingestion_res.interim_parquet_path,
            "processed_parquet": str(processed_path),
            "dataset_metadata": ingestion_res.metadata_path,
            "feature_manifest": str(manifest_path),
            "split_manifest": str(Path(paths["metadata_dir"]) / "split_manifest.json"),
            "quality_report_json": str(quality_json),
            "quality_report_md": str(quality_md),
            "eda_summary_json": str(Path(paths["eda_dir"]) / "eda_summary.json"),
            "train_eda_summary_json": str(train_eda_dir / "train_eda_summary.json"),
            "graph_exploration_json": str(Path(paths["eda_dir"]) / "graph_exploration.json"),
            "figures": eda_summary["visualizations"],
        },
    }

    run_log_path = Path(paths["metadata_dir"]) / "pipeline_run_metadata.json"
    run_log_path.write_text(json.dumps(run_record, indent=2), encoding="utf-8")
    return run_record


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for reproducible Module 2 pipeline."""
    parser = argparse.ArgumentParser(description="Run full Module 2 preparation and EDA pipeline.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data.yaml")
    parser.add_argument("--profile", choices=["lightweight", "full"], default="lightweight")
    parser.add_argument("--csv", default=None, help="Optional override CSV path")
    args = parser.parse_args(argv)

    try:
        record = run_module2_pipeline(
            config_path=args.config, profile=args.profile, csv_override=args.csv
        )
    except DatasetNotFoundError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2

    print(
        f"Module 2 pipeline completed in {record['duration_seconds']}s "
        f"(profile={record['profile']}, checksum={record['dataset_checksum_sha256']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
