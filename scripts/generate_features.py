"""CLI script to execute Module 3 chronological feature engineering on PaySim splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.features.feature_pipeline import execute_feature_engineering_pipeline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Generate train/validation/test feature datasets, registry, quality report, and benchmarks."""
    parser = argparse.ArgumentParser(description="Generate Module 3 point-in-time features.")
    parser.add_argument("--config", default="configs/features.yaml", help="Path to features.yaml")
    parser.add_argument("--profile", default="lightweight", help="Processing profile label")
    args = parser.parse_args(argv)

    result = execute_feature_engineering_pipeline(
        config_path=args.config,
        profile_label=args.profile,
    )
    bench = result["benchmarks"]
    print(
        json.dumps(
            {
                "status": "ok",
                "feature_version": result["manifest"]["feature_version"],
                "transactions_processed": bench["transactions_processed"],
                "generated_feature_count": bench["generated_feature_count"],
                "duration_seconds": bench["execution_duration_seconds"],
                "throughput_tx_per_second": bench["throughput_tx_per_second"],
                "peak_traced_memory_mb": bench["peak_traced_memory_mb"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
