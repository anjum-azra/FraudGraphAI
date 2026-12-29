"""Read-only cached graph analytics & bounded neighborhood investigation service."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from app.core.config import Settings
from app.core.exceptions import ResourceNotFoundError
from app.schemas.graph import (
    AccountRelationshipsResponse,
    GraphBenchmarksResponse,
    GraphFeatureRegistryResponse,
    GraphInvestigationResponse,
    GraphModelComparisonResponse,
    GraphStatusResponse,
    GraphSummaryResponse,
    PaginatedPatternsResponse,
    PaginatedRingsResponse,
    TransactionEvidenceResponse,
)
from graph.investigation import GraphInvestigationService, investigate_account_neighborhood


@lru_cache(maxsize=4)
def _load_cached_graph_bundle(index_path_str: str, mtime_ns: int) -> dict[str, Any]:
    """Cache loaded MultiDiGraph + snapshot index in memory across API requests."""
    del mtime_ns  # Keyed in cache for invalidation when artifact is rebuilt
    bundle: dict[str, Any] = joblib.load(Path(index_path_str))
    return bundle


class GraphAnalyticsService:
    """Serves precomputed Module 6 graph summaries, patterns, rings, and investigations."""

    def __init__(self, settings: Settings) -> None:
        self.root = Path(settings.dataset_artifacts_root)
        self.graph_dir = self.root / "artifacts" / "graph"
        self.g_feat_dir = self.root / "data" / "processed" / "features" / "v1_graph"
        self.reports_dir = self.root / "reports" / "graph"

    def _read_json(self, path: Path, name: str) -> dict[str, Any]:
        if not path.exists():
            raise ResourceNotFoundError(
                f"Graph artifact '{name}' is not available yet. "
                "Run scripts/build_graph_intelligence.py first.",
                error_code="GRAPH_ARTIFACT_NOT_FOUND",
            )
        return dict(json.loads(path.read_text(encoding="utf-8")))

    def _get_investigation_service(self) -> GraphInvestigationService:
        idx_path = self.graph_dir / "graph_snapshot_index.joblib"
        if not idx_path.exists():
            raise ResourceNotFoundError(
                "Graph snapshot index is not available yet. "
                "Run scripts/build_graph_intelligence.py first.",
                error_code="GRAPH_ARTIFACT_NOT_FOUND",
            )
        mtime_ns = idx_path.stat().st_mtime_ns
        bundle = _load_cached_graph_bundle(str(idx_path), mtime_ns)
        return GraphInvestigationService(
            store=bundle["store"],
            snapshot=bundle["snapshot"],
            patterns=bundle["patterns"],
            rings=bundle["rings"],
            tx_lookup=bundle["tx_lookup"],
            extractor=bundle["extractor"],
        )

    def get_status(self) -> GraphStatusResponse:
        """Return Module 6 graph artifact availability status."""
        manifest_path = self.graph_dir / "manifest.json"
        index_path = self.graph_dir / "graph_snapshot_index.joblib"
        reg_path = self.g_feat_dir / "graph_feature_registry.json"
        patterns_path = self.reports_dir / "patterns.json"
        rings_path = self.reports_dir / "rings.json"
        comp_path = self.reports_dir / "graph_model_comparison.json"
        bench_path = self.reports_dir / "graph_benchmarks.json"

        artifacts = {
            "manifest": manifest_path.exists(),
            "graph_snapshot_index": index_path.exists(),
            "graph_feature_registry": reg_path.exists(),
            "patterns": patterns_path.exists(),
            "rings": rings_path.exists(),
            "graph_model_comparison": comp_path.exists(),
            "graph_benchmarks": bench_path.exists(),
        }
        man: dict[str, Any] = {}
        if manifest_path.exists():
            man = json.loads(manifest_path.read_text(encoding="utf-8"))

        return GraphStatusResponse(
            profile=man.get("profile"),
            ready=all(artifacts.values()),
            dataset_version=man.get("dataset_version"),
            feature_version=man.get("feature_version"),
            graph_nodes=man.get("graph_nodes"),
            graph_agg_edges=man.get("graph_agg_edges"),
            graph_multi_edges=man.get("graph_multi_edges"),
            updated_at_utc=man.get("updated_at_utc"),
            available_artifacts=artifacts,
        )

    def get_summary(self) -> GraphSummaryResponse:
        """Return overall graph topology counts, pattern/ring counts, and limitations."""
        man = self._read_json(self.graph_dir / "manifest.json", "manifest")
        return GraphSummaryResponse(**man)

    def investigate_account(
        self,
        *,
        account_id: str,
        hops: int = 2,
        direction: str = "both",
        step_min: int | None = None,
        step_max: int | None = None,
        tx_types: set[str] | None = None,
        min_amount: float = 0.0,
        max_nodes: int = 80,
        max_edges: int = 200,
    ) -> GraphInvestigationResponse:
        """Execute bounded 1..3-hop neighborhood investigation on cached MultiDiGraph."""
        svc = self._get_investigation_service()
        res = investigate_account_neighborhood(
            account_id=account_id,
            store=svc.store,
            snapshot=svc.snapshot,
            patterns=svc.patterns,
            hops=hops,
            direction=direction,
            step_min=step_min,
            step_max=step_max,
            tx_types=tx_types,
            min_amount=min_amount,
            max_nodes=max_nodes,
            max_edges=max_edges,
        )
        return GraphInvestigationResponse(**res)

    def get_account_relationships(self, account_id: str) -> AccountRelationshipsResponse:
        """Return 1-hop relationship summary and ranked direct counterparties."""
        svc = self._get_investigation_service()
        inv = investigate_account_neighborhood(
            account_id=account_id,
            store=svc.store,
            snapshot=svc.snapshot,
            patterns=svc.patterns,
            hops=1,
            max_nodes=50,
            max_edges=200,
        )
        cp_stats: dict[str, dict[str, Any]] = {}
        for edge in inv["edges"]:
            src = str(edge["source"])
            dst = str(edge["target"])
            other = dst if src == account_id else src
            row = cp_stats.setdefault(
                other,
                {
                    "counterparty_id": other,
                    "outgoing_tx": 0,
                    "incoming_tx": 0,
                    "outgoing_volume": 0.0,
                    "incoming_volume": 0.0,
                },
            )
            if src == account_id:
                row["outgoing_tx"] += 1
                row["outgoing_volume"] = round(row["outgoing_volume"] + float(edge["amount"]), 2)
            else:
                row["incoming_tx"] += 1
                row["incoming_volume"] = round(row["incoming_volume"] + float(edge["amount"]), 2)

        ranked = sorted(
            cp_stats.values(),
            key=lambda r: (
                r["outgoing_tx"] + r["incoming_tx"],
                r["outgoing_volume"] + r["incoming_volume"],
            ),
            reverse=True,
        )[:25]

        return AccountRelationshipsResponse(
            account_id=account_id,
            found=bool(inv["found"]),
            graph_snapshot_version=str(inv["graph_snapshot_version"]),
            graph_risk_signal=float(inv["graph_risk_signal"]),
            indicators=list(inv["indicators"]),
            relationship_summary=dict(inv["relationship_summary"]),
            top_counterparties=ranked,
            matched_patterns=list(inv["matched_patterns"]),
        )

    def get_patterns(
        self,
        *,
        limit: int = 25,
        offset: int = 0,
        pattern_type: str | None = None,
    ) -> PaginatedPatternsResponse:
        """Return paginated structural suspicious pattern candidates."""
        data = self._read_json(self.reports_dir / "patterns.json", "patterns")
        items = list(data["items"])
        if pattern_type:
            items = [p for p in items if p["pattern_type"] == pattern_type]
        return PaginatedPatternsResponse(
            total=len(items),
            limit=limit,
            offset=offset,
            items=items[offset : offset + limit],
        )

    def get_rings(self, *, limit: int = 20, offset: int = 0) -> PaginatedRingsResponse:
        """Return paginated structural fraud ring candidates."""
        data = self._read_json(self.reports_dir / "rings.json", "rings")
        items = list(data["items"])
        return PaginatedRingsResponse(
            total=len(items),
            limit=limit,
            offset=offset,
            items=items[offset : offset + limit],
        )

    def get_transaction_evidence(self, tx_id: str) -> TransactionEvidenceResponse:
        """Return supporting graph feature vector and patterns for one transaction."""
        svc = self._get_investigation_service()
        ev = svc.get_transaction_evidence(tx_id)
        if ev is None:
            raise ResourceNotFoundError(
                f"Transaction ID {tx_id} was not found in the graph index.",
                error_code="TRANSACTION_NOT_FOUND",
            )
        return TransactionEvidenceResponse(**ev)

    def get_feature_registry(self) -> GraphFeatureRegistryResponse:
        """Return Module 6 graph feature metadata and Feature Set E dimensionality."""
        reg = self._read_json(
            self.g_feat_dir / "graph_feature_registry.json", "graph_feature_registry"
        )
        return GraphFeatureRegistryResponse(**reg)

    def get_model_comparison(self) -> GraphModelComparisonResponse:
        """Return controlled Experiments A-D graph ML comparison report."""
        comp = self._read_json(
            self.reports_dir / "graph_model_comparison.json", "graph_model_comparison"
        )
        return GraphModelComparisonResponse(**comp)

    def get_benchmarks(self) -> GraphBenchmarksResponse:
        """Return measured graph build, pattern, ML, and query benchmarks."""
        bench = self._read_json(self.reports_dir / "graph_benchmarks.json", "graph_benchmarks")
        synth = (
            json.loads(
                (self.reports_dir / "synthetic_pattern_tests.json").read_text(encoding="utf-8")
            )
            if (self.reports_dir / "synthetic_pattern_tests.json").exists()
            else None
        )
        return GraphBenchmarksResponse(**bench, synthetic_pattern_tests=synth)
