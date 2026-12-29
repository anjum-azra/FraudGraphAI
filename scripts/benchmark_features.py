"""CLI script to report or re-benchmark offline vs online sequential feature latency."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.features.feature_pipeline import FeatureEngineeringPipeline, load_feature_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Measure single-transaction sequential replay latency on a small PaySim slice."""
    parser = argparse.ArgumentParser(
        description="Benchmark sequential online feature transformation."
    )
    parser.add_argument("--config", default="configs/features.yaml")
    parser.add_argument("--sample-rows", type=int, default=2000)
    args = parser.parse_args(argv)

    cfg = load_feature_config(args.config)
    val_path = Path("data/processed/val.parquet")
    if not val_path.exists():
        print("Validation split not found; run Module 2 pipeline first.", file=sys.stderr)
        return 1

    df = pd.read_parquet(val_path, engine="pyarrow").head(args.sample_rows)
    pipeline = FeatureEngineeringPipeline(
        windows=tuple(int(w) for w in cfg["windows"]["rolling_hours"]),
        min_history_for_zscore=int(cfg["behavioral"]["min_history_for_zscore"]),
    )
    state = pipeline.create_state()
    records = df.to_dict(orient="records")

    t0 = time.perf_counter()
    for rec in records:
        pipeline.transform_single_transaction(rec, state, commit_state=True)
    elapsed = time.perf_counter() - t0

    print(
        json.dumps(
            {
                "mode": "sequential_online_simulation",
                "transactions_scored": len(records),
                "duration_seconds": round(elapsed, 4),
                "throughput_tx_per_second": round(len(records) / elapsed, 2)
                if elapsed > 0
                else 0.0,
                "mean_latency_ms": round((elapsed * 1000.0) / max(len(records), 1), 4),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
