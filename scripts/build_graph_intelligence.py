"""CLI script to execute Module 6 temporal graph intelligence and ML ablation pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from graph.evaluation import run_module6_graph_pipeline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Build temporal PaySim graph, Feature Set E, patterns/rings, and ML comparisons."""
    parser = argparse.ArgumentParser(description="Run Module 6 Graph Intelligence pipeline.")
    parser.add_argument("--config", default="configs/graph.yaml", help="Path to graph.yaml")
    args = parser.parse_args(argv)

    result = run_module6_graph_pipeline(config_path=args.config)
    man = result["manifest"]
    bench = result["benchmarks"]
    print(
        json.dumps(
            {
                "status": "ok",
                "profile": man["profile"],
                "graph_nodes": man["graph_nodes"],
                "graph_agg_edges": man["graph_agg_edges"],
                "graph_multi_edges": man["graph_multi_edges"],
                "new_graph_features_count": man["new_graph_features_count"],
                "total_feature_set_e_count": man["total_feature_set_e_count"],
                "pattern_candidates_count": man["pattern_candidates_count"],
                "fraud_ring_candidates_count": man["fraud_ring_candidates_count"],
                "synthetic_passed": result["synthetic_pattern_tests"]["correctly_detected"],
                "synthetic_expected": result["synthetic_pattern_tests"]["expected_patterns"],
                "verdict": result["verdict"],
                "duration_seconds": bench["total_pipeline_duration_seconds"],
                "peak_traced_memory_mb": bench["peak_traced_memory_mb"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
