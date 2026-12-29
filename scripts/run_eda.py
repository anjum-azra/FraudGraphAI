"""Run exploratory data analysis, statistical tests, graph exploration, and 15 charts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.analysis.eda import run_full_eda  # noqa: E402
from ml.data.schema import load_data_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to generate EDA outputs and visualizations from processed data."""
    parser = argparse.ArgumentParser(description="Run Module 2 EDA and graph exploration.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data config YAML")
    parser.add_argument(
        "--profile",
        choices=["lightweight", "full"],
        default="lightweight",
        help="Execution profile",
    )
    args = parser.parse_args(argv)

    cfg = load_data_config(args.config)
    paths = cfg["paths"]
    prof_cfg = cfg["profiles"][args.profile]
    processed_path = Path(paths["processed_dir"]) / "paysim_processed.parquet"
    split_manifest_path = Path(paths["metadata_dir"]) / "split_manifest.json"

    if not processed_path.exists():
        print(
            f"Processed dataset not found at '{processed_path}'. Run prepare_dataset.py first.",
            file=sys.stderr,
        )
        return 1

    df = pd.read_parquet(processed_path, engine="pyarrow")
    split_manifest = (
        json.loads(split_manifest_path.read_text(encoding="utf-8"))
        if split_manifest_path.exists()
        else None
    )

    summary = run_full_eda(
        df,
        eda_dir=paths["eda_dir"],
        figures_dir=paths["figures_dir"],
        split_manifest=split_manifest,
        graph_max_edges=int(prof_cfg["graph_max_edges"]),
        graph_max_steps=prof_cfg["graph_max_steps"],
        dataset_label=f"PaySim ({args.profile}, Simulated)",
    )
    print(
        f"EDA completed: {summary['overview']['total_transactions']:,} rows, "
        f"{len(summary['visualizations'])} figures saved to {paths['figures_dir']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
