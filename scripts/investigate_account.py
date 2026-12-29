"""CLI harness to inspect a multi-hop account neighborhood from the cached graph index."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from graph.investigation import investigate_account_neighborhood  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Query bounded 1..3-hop neighborhood for an account from artifacts/graph/."""
    parser = argparse.ArgumentParser(description="Investigate an account graph neighborhood.")
    parser.add_argument("--account-id", default=None, help="Account ID (defaults to sample)")
    parser.add_argument("--hops", type=int, default=2, help="Neighborhood hop depth (1-3)")
    parser.add_argument("--direction", default="both", choices=["both", "in", "out"])
    parser.add_argument("--min-amount", type=float, default=0.0)
    parser.add_argument(
        "--index-path",
        default="artifacts/graph/graph_snapshot_index.joblib",
        help="Cached graph index artifact path",
    )
    args = parser.parse_args(argv)

    idx_path = Path(args.index_path)
    if not idx_path.exists():
        raise FileNotFoundError(
            f"Graph index not found at '{idx_path}'. Run scripts/build_graph_intelligence.py first."
        )

    bundle = joblib.load(idx_path)
    account = args.account_id
    if not account:
        man_path = idx_path.parent / "manifest.json"
        if man_path.exists():
            account = json.loads(man_path.read_text(encoding="utf-8"))["default_sample_account"]
        else:
            account = next(iter(bundle["store"].agg_digraph.nodes()))

    res = investigate_account_neighborhood(
        account_id=account,
        store=bundle["store"],
        snapshot=bundle["snapshot"],
        patterns=bundle["patterns"],
        hops=args.hops,
        direction=args.direction,
        min_amount=args.min_amount,
    )
    print(
        json.dumps(
            {
                "account_id": res["account_id"],
                "found": res["found"],
                "hops": res["hops"],
                "node_count": len(res["nodes"]),
                "edge_count": len(res["edges"]),
                "graph_risk_signal": res["graph_risk_signal"],
                "indicators": res["indicators"],
                "relationship_summary": res["relationship_summary"],
                "chronological_paths_count": len(res["chronological_paths"]),
                "query_duration_ms": res["query_duration_ms"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
