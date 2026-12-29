"""Bounded multi-hop account neighborhood investigation and graph evidence service."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from graph.features import GRAPH_FEATURE_NAMES, GraphFeatureExtractor
from graph.patterns import FraudRingCandidate, PatternCandidate
from graph.store import HistoricalGraphSnapshot, NetworkXGraphStore


def _compute_heuristic_graph_signal(
    *,
    account_id: str,
    store: NetworkXGraphStore,
    snapshot: HistoricalGraphSnapshot,
    matched_patterns: list[PatternCandidate],
) -> tuple[float, list[str]]:
    """Compute heuristic [0, 100] graph topology signal + factual structural indicators.

    Explicitly NOT a calibrated fraud probability; reflects structural connectivity only.
    """
    dig = store.agg_digraph
    if account_id not in dig:
        return 0.0, ["Account has zero committed historical transactions in the current graph."]

    in_deg = dig.in_degree(account_id)
    out_deg = dig.out_degree(account_id)
    scc_sz = snapshot.scc_size.get(account_id, 1)
    pr = snapshot.pagerank.get(account_id, 0.0)
    comm_sz = snapshot.community_size.get(account_id, 1)

    indicators: list[str] = []
    score = 0.0

    if matched_patterns:
        score += min(45.0, 15.0 * len(matched_patterns))
        ptypes = sorted({p.pattern_type for p in matched_patterns})
        indicators.append(
            f"Account appears in {len(matched_patterns)} structural pattern candidate(s): "
            f"{', '.join(ptypes)}."
        )
    if scc_sz >= 2:
        score += min(25.0, 8.0 * scc_sz)
        indicators.append(
            f"Belongs to a strongly connected component of size {scc_sz} "
            "(directed cycle reachability)."
        )
    if in_deg >= 4 or out_deg >= 4:
        score += min(15.0, 1.5 * max(in_deg, out_deg))
        indicators.append(
            f"Elevated counterparty connectivity (in_degree={in_deg}, out_degree={out_deg})."
        )
    if comm_sz >= 4:
        score += min(10.0, 1.0 * comm_sz)
        indicators.append(f"Member of Louvain structural community of {comm_sz} accounts.")
    if pr > 1e-4:
        score += 5.0
        indicators.append(f"Above-baseline weighted PageRank centrality ({pr:.6f}).")

    if not indicators:
        indicators.append(
            f"Low-connectivity account (in_degree={in_deg}, out_degree={out_deg}, SCC=1)."
        )

    return round(min(100.0, score), 2), indicators


def investigate_account_neighborhood(
    *,
    account_id: str,
    store: NetworkXGraphStore,
    snapshot: HistoricalGraphSnapshot,
    patterns: list[PatternCandidate],
    hops: int = 2,
    direction: str = "both",
    step_min: int | None = None,
    step_max: int | None = None,
    tx_types: set[str] | None = None,
    min_amount: float = 0.0,
    max_nodes: int = 80,
    max_edges: int = 200,
) -> dict[str, Any]:
    """Explore bounded 1..3-hop neighborhood with chronological multi-hop paths."""
    t0 = time.perf_counter()
    eff_hops = max(1, min(3, int(hops)))
    eff_max_nodes = max(5, min(250, int(max_nodes)))
    eff_max_edges = max(10, min(500, int(max_edges)))
    eff_dir = direction if direction in {"both", "in", "out"} else "both"

    pattern_by_acc: dict[str, list[PatternCandidate]] = {}
    for pat in patterns:
        for acc in pat.involved_accounts:
            pattern_by_acc.setdefault(acc, []).append(pat)

    dig = store.agg_digraph
    if account_id not in dig:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "account_id": account_id,
            "found": False,
            "hops": eff_hops,
            "direction": eff_dir,
            "graph_snapshot_version": f"step-{snapshot.snapshot_step}",
            "graph_risk_signal": 0.0,
            "graph_risk_disclaimer": (
                "Heuristic structural graph signal (0-100); NOT a calibrated fraud probability."
            ),
            "connectivity_disclaimer": (
                "Multi-hop graph connectivity indicates transaction adjacency only, "
                "not verified end-to-end fund tracing."
            ),
            "indicators": ["Account not found in historical graph."],
            "relationship_summary": {
                "in_degree": 0,
                "out_degree": 0,
                "in_volume": 0.0,
                "out_volume": 0.0,
                "reciprocal_counterparties": 0,
                "community_size": 0,
                "scc_size": 0,
                "wcc_size": 0,
                "pagerank": 0.0,
            },
            "nodes": [],
            "edges": [],
            "chronological_paths": [],
            "matched_patterns": [],
            "supporting_tx_ids": [],
            "query_duration_ms": elapsed_ms,
        }

    # Bounded BFS up to eff_hops collecting up to eff_max_nodes
    visited_hop: dict[str, int] = {account_id: 0}
    queue: deque[tuple[str, int]] = deque([(account_id, 0)])
    while queue and len(visited_hop) < eff_max_nodes:
        curr, dist = queue.popleft()
        if dist >= eff_hops:
            continue
        nbrs = store.get_neighbors(curr, direction=eff_dir)
        # Prioritize higher-degree / pattern-involved neighbors deterministically
        sorted_nbrs = sorted(
            nbrs,
            key=lambda n: (len(pattern_by_acc.get(n, [])), dig.degree(n)),
            reverse=True,
        )
        for nbr in sorted_nbrs:
            if nbr not in visited_hop:
                visited_hop[nbr] = dist + 1
                queue.append((nbr, dist + 1))
                if len(visited_hop) >= eff_max_nodes:
                    break

    selected_nodes = set(visited_hop.keys())

    # Collect filtered individual transaction edges inside selected_nodes (capped cleanly)
    edges_out: list[dict[str, Any]] = []
    supporting_tx_ids: list[str] = []
    for u in selected_nodes:
        if u not in store.multigraph:
            continue
        for v in store.multigraph.successors(u):
            if v not in selected_nodes:
                continue
            is_recip = dig.has_edge(v, u)
            for _, data in store.multigraph[u][v].items():
                s = int(data["step"])
                amt = float(data["amount"])
                t_type = str(data["tx_type"])
                if step_min is not None and s < step_min:
                    continue
                if step_max is not None and s > step_max:
                    continue
                if tx_types and t_type not in tx_types:
                    continue
                if amt < min_amount:
                    continue
                tid = str(data["tx_id"])
                edges_out.append(
                    {
                        "tx_id": tid,
                        "source": u,
                        "target": v,
                        "amount": round(amt, 2),
                        "tx_type": t_type,
                        "step": s,
                        "is_reciprocal": is_recip,
                    }
                )
                supporting_tx_ids.append(tid)
                if len(edges_out) >= eff_max_edges:
                    break
            if len(edges_out) >= eff_max_edges:
                break
        if len(edges_out) >= eff_max_edges:
            break

    # Trim orphan nodes if edge filters removed all edges to them (keep center always)
    connected_by_filtered = {account_id}
    for e in edges_out:
        connected_by_filtered.add(str(e["source"]))
        connected_by_filtered.add(str(e["target"]))

    nodes_out: list[dict[str, Any]] = []
    for nid in sorted(connected_by_filtered, key=lambda n: (visited_hop.get(n, 99), n)):
        pats = pattern_by_acc.get(nid, [])
        nodes_out.append(
            {
                "id": nid,
                "is_target": nid == account_id,
                "hop_distance": visited_hop.get(nid, 0),
                "in_degree": int(dig.in_degree(nid)),
                "out_degree": int(dig.out_degree(nid)),
                "in_volume": round(float(store.node_in_volume.get(nid, 0.0)), 2),
                "out_volume": round(float(store.node_out_volume.get(nid, 0.0)), 2),
                "wcc_size": int(snapshot.wcc_size.get(nid, 1)),
                "scc_size": int(snapshot.scc_size.get(nid, 1)),
                "community_id": int(snapshot.community_id.get(nid, 0)),
                "pagerank": round(float(snapshot.pagerank.get(nid, 0.0)), 8),
                "is_flagged_pattern": len(pats) > 0,
                "pattern_types": sorted({p.pattern_type for p in pats}),
            }
        )

    # Bounded chronological multi-hop paths starting/ending at account_id (step_1 <= step_2 ...)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for e in edges_out:
        by_src.setdefault(str(e["source"]), []).append(e)

    chronological_paths: list[dict[str, Any]] = []
    for e1 in by_src.get(account_id, [])[:25]:
        mid = str(e1["target"])
        for e2 in by_src.get(mid, [])[:10]:
            if int(e2["step"]) >= int(e1["step"]) and str(e2["target"]) != account_id:
                chronological_paths.append(
                    {
                        "accounts": [account_id, mid, str(e2["target"])],
                        "tx_ids": [str(e1["tx_id"]), str(e2["tx_id"])],
                        "steps": [int(e1["step"]), int(e2["step"])],
                        "amounts": [float(e1["amount"]), float(e2["amount"])],
                        "hop_count": 2,
                    }
                )
            if len(chronological_paths) >= 15:
                break
        if len(chronological_paths) >= 15:
            break

    matched = pattern_by_acc.get(account_id, [])
    risk_signal, indicators = _compute_heuristic_graph_signal(
        account_id=account_id,
        store=store,
        snapshot=snapshot,
        matched_patterns=matched,
    )

    succ_set = set(dig.successors(account_id))
    pred_set = set(dig.predecessors(account_id))
    recip_count = len(succ_set & pred_set)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "account_id": account_id,
        "found": True,
        "hops": eff_hops,
        "direction": eff_dir,
        "graph_snapshot_version": f"step-{snapshot.snapshot_step}",
        "graph_risk_signal": risk_signal,
        "graph_risk_disclaimer": (
            "Heuristic structural graph signal (0-100); NOT a calibrated fraud probability."
        ),
        "connectivity_disclaimer": (
            "Multi-hop graph connectivity indicates transaction adjacency only, "
            "not verified end-to-end fund tracing."
        ),
        "indicators": indicators,
        "relationship_summary": {
            "in_degree": int(dig.in_degree(account_id)),
            "out_degree": int(dig.out_degree(account_id)),
            "in_volume": round(float(store.node_in_volume.get(account_id, 0.0)), 2),
            "out_volume": round(float(store.node_out_volume.get(account_id, 0.0)), 2),
            "reciprocal_counterparties": recip_count,
            "community_size": int(snapshot.community_size.get(account_id, 1)),
            "scc_size": int(snapshot.scc_size.get(account_id, 1)),
            "wcc_size": int(snapshot.wcc_size.get(account_id, 1)),
            "pagerank": round(float(snapshot.pagerank.get(account_id, 0.0)), 8),
        },
        "nodes": nodes_out,
        "edges": edges_out,
        "chronological_paths": chronological_paths,
        "matched_patterns": [p.to_dict() for p in matched[:20]],
        "supporting_tx_ids": supporting_tx_ids[:100],
        "query_duration_ms": elapsed_ms,
    }


@dataclass
class GraphInvestigationService:
    """Reusable graph intelligence service returning features, patterns, rings, and evidence."""

    store: NetworkXGraphStore
    snapshot: HistoricalGraphSnapshot
    patterns: list[PatternCandidate]
    rings: list[FraudRingCandidate]
    tx_lookup: dict[str, dict[str, Any]]
    extractor: GraphFeatureExtractor

    def investigate(self, account_id: str, **kwargs: Any) -> dict[str, Any]:
        """Execute bounded multi-hop neighborhood investigation."""
        return investigate_account_neighborhood(
            account_id=account_id,
            store=self.store,
            snapshot=self.snapshot,
            patterns=self.patterns,
            **kwargs,
        )

    def get_transaction_evidence(self, tx_id: str | int) -> dict[str, Any] | None:
        """Return structural graph context and pattern links for one transaction ID."""
        tid = str(tx_id)
        tx = self.tx_lookup.get(tid)
        if tx is None:
            return None
        orig = str(tx["nameOrig"])
        dest = str(tx["nameDest"])
        step = int(tx["step"])
        vec = self.extractor.extract_single_transaction(
            store=self.store,
            snapshot=self.snapshot,
            step=step,
            orig=orig,
            dest=dest,
        )
        matched = [
            p.to_dict()
            for p in self.patterns
            if tid in p.supporting_tx_ids
            or orig in p.involved_accounts
            or dest in p.involved_accounts
        ][:15]
        sig, inds = _compute_heuristic_graph_signal(
            account_id=orig,
            store=self.store,
            snapshot=self.snapshot,
            matched_patterns=[
                p
                for p in self.patterns
                if orig in p.involved_accounts or dest in p.involved_accounts
            ],
        )
        return {
            "tx_id": tid,
            "step": step,
            "tx_type": str(tx["type"]),
            "amount": round(float(tx["amount"]), 2),
            "nameOrig": orig,
            "nameDest": dest,
            "graph_snapshot_version": f"step-{self.snapshot.snapshot_step}",
            "graph_risk_signal": sig,
            "indicators": inds,
            "graph_feature_vector": {k: round(float(vec[k]), 6) for k in GRAPH_FEATURE_NAMES},
            "matched_patterns": matched,
        }
