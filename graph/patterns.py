"""Bounded suspicious graph pattern and fraud ring candidate detectors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import networkx as nx

from graph.store import NetworkXGraphStore


@dataclass(frozen=True, slots=True)
class PatternCandidate:
    """Structured output for one detected structural transaction pattern."""

    pattern_id: str
    pattern_type: str
    involved_accounts: list[str]
    supporting_tx_ids: list[str]
    time_window: dict[str, int]
    pattern_strength: float
    evidence_summary: str
    rule_version: str = "graph-rules-v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FraudRingCandidate:
    """Candidate dense/cyclic account community surfaced for human investigation."""

    candidate_id: str
    account_count: int
    supporting_tx_count: int
    total_volume: float
    density: float
    structural_patterns: list[str]
    step_min: int
    step_max: int
    supporting_tx_ids: list[str]
    accounts: list[str]
    notice: str = (
        "Structural network candidate identified via graph topology only; "
        "not confirmed fraud or money laundering."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _collect_tx_ids_for_edges(
    store: NetworkXGraphStore,
    edge_pairs: list[tuple[str, str]],
    *,
    limit: int = 50,
) -> tuple[list[str], int, int, float]:
    """Extract supporting tx_ids, min/max step, and total volume across directed edges."""
    tx_ids: list[str] = []
    steps: list[int] = []
    total_vol = 0.0
    for u, v in edge_pairs:
        if store.multigraph.has_edge(u, v):
            for _, data in store.multigraph[u][v].items():
                tx_ids.append(str(data["tx_id"]))
                steps.append(int(data["step"]))
                total_vol += float(data["amount"])
                if len(tx_ids) >= limit:
                    break
        if len(tx_ids) >= limit:
            break
    s_min = min(steps) if steps else 0
    s_max = max(steps) if steps else 0
    return tx_ids, s_min, s_max, round(total_vol, 2)


def detect_suspicious_patterns(
    store: NetworkXGraphStore,
    *,
    cfg: dict[str, Any] | None = None,
    random_seed: int = 42,
) -> list[PatternCandidate]:
    """Detect bounded fan-in, fan-out, cycles, rapid chains, reciprocal, dense, pass-through."""
    p_cfg = cfg or {}
    rule_ver = str(p_cfg.get("rule_version", "graph-rules-v1"))
    fan_in_min = int(p_cfg.get("fan_in_min_senders", 4))
    fan_out_min = int(p_cfg.get("fan_out_min_receivers", 4))
    max_cycle_len = int(p_cfg.get("max_cycle_length", 4))
    max_cycles_scan = int(p_cfg.get("max_cycles_scanned", 50))
    rapid_gap = int(p_cfg.get("rapid_multihop_max_step_gap", 2))
    min_recip_tx = int(p_cfg.get("min_reciprocal_tx", 2))
    dense_min_nodes = int(p_cfg.get("dense_community_min_nodes", 3))
    dense_min_dens = float(p_cfg.get("dense_community_min_density", 0.25))
    pass_min_tx = int(p_cfg.get("passthrough_min_tx", 4))
    pass_min_ratio = float(p_cfg.get("passthrough_min_ratio", 0.7))

    dig = store.agg_digraph
    patterns: list[PatternCandidate] = []
    idx = 1

    # 1. Fan-in patterns (high unique incoming senders -> single account)
    fan_in_nodes = sorted(
        [(n, dig.in_degree(n)) for n in dig.nodes() if dig.in_degree(n) >= fan_in_min],
        key=lambda x: x[1],
        reverse=True,
    )[:25]
    for node, deg in fan_in_nodes:
        preds = list(dig.predecessors(node))[:25]
        tx_ids, s_min, s_max, vol = _collect_tx_ids_for_edges(store, [(p, node) for p in preds])
        patterns.append(
            PatternCandidate(
                pattern_id=f"PAT-FANIN-{idx:04d}",
                pattern_type="fan_in",
                involved_accounts=[node, *preds],
                supporting_tx_ids=tx_ids,
                time_window={"step_min": s_min, "step_max": s_max},
                pattern_strength=round(float(deg), 2),
                evidence_summary=(
                    f"{deg} unique origin accounts transferred total volume {vol:,.2f} "
                    f"into destination account {node}."
                ),
                rule_version=rule_ver,
            )
        )
        idx += 1

    # 2. Fan-out patterns (single sender -> many unique receivers)
    fan_out_nodes = sorted(
        [(n, dig.out_degree(n)) for n in dig.nodes() if dig.out_degree(n) >= fan_out_min],
        key=lambda x: x[1],
        reverse=True,
    )[:25]
    for node, deg in fan_out_nodes:
        succs = list(dig.successors(node))[:25]
        tx_ids, s_min, s_max, vol = _collect_tx_ids_for_edges(store, [(node, s) for s in succs])
        patterns.append(
            PatternCandidate(
                pattern_id=f"PAT-FANOUT-{idx:04d}",
                pattern_type="fan_out",
                involved_accounts=[node, *succs],
                supporting_tx_ids=tx_ids,
                time_window={"step_min": s_min, "step_max": s_max},
                pattern_strength=round(float(deg), 2),
                evidence_summary=(
                    f"Origin account {node} distributed total volume {vol:,.2f} "
                    f"across {deg} unique destination accounts."
                ),
                rule_version=rule_ver,
            )
        )
        idx += 1

    # 3. Reciprocal relationships (u <-> v repeated bidirectional activity)
    seen_pairs: set[tuple[str, str]] = set()
    recip_candidates: list[tuple[str, str, int]] = []
    for u, v in dig.edges():
        if dig.has_edge(v, u):
            pair = (u, v) if u <= v else (v, u)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                tot_tx = int(dig[u][v]["tx_count"] + dig[v][u]["tx_count"])
                if tot_tx >= min_recip_tx:
                    recip_candidates.append((u, v, tot_tx))
    recip_candidates.sort(key=lambda x: x[2], reverse=True)
    for u, v, tot_tx in recip_candidates[:25]:
        tx_ids, s_min, s_max, vol = _collect_tx_ids_for_edges(store, [(u, v), (v, u)])
        patterns.append(
            PatternCandidate(
                pattern_id=f"PAT-RECIP-{idx:04d}",
                pattern_type="reciprocal",
                involved_accounts=[u, v],
                supporting_tx_ids=tx_ids,
                time_window={"step_min": s_min, "step_max": s_max},
                pattern_strength=round(float(tot_tx), 2),
                evidence_summary=(
                    f"Bidirectional transfers between {u} and {v} "
                    f"({tot_tx} transactions, total volume {vol:,.2f})."
                ),
                rule_version=rule_ver,
            )
        )
        idx += 1

    # 4. Bounded circular transfer cycles inside non-trivial SCCs (length <= max_cycle_len)
    cycles_found = 0
    for scc in nx.strongly_connected_components(dig):
        if len(scc) < 2:
            continue
        sub_scc = dig.subgraph(scc)
        for cyc in nx.simple_cycles(sub_scc, length_bound=max_cycle_len):
            if len(cyc) < 2:
                continue
            edge_pairs = [(cyc[i], cyc[(i + 1) % len(cyc)]) for i in range(len(cyc))]
            tx_ids, s_min, s_max, vol = _collect_tx_ids_for_edges(store, edge_pairs)
            patterns.append(
                PatternCandidate(
                    pattern_id=f"PAT-CYCLE-{idx:04d}",
                    pattern_type="circular_transfer",
                    involved_accounts=list(cyc),
                    supporting_tx_ids=tx_ids,
                    time_window={"step_min": s_min, "step_max": s_max},
                    pattern_strength=round(float(len(cyc)), 2),
                    evidence_summary=(
                        f"Directed transaction cycle of length {len(cyc)} involving accounts "
                        f"{', '.join(cyc)} (volume {vol:,.2f})."
                    ),
                    rule_version=rule_ver,
                )
            )
            idx += 1
            cycles_found += 1
            if cycles_found >= max_cycles_scan:
                break
        if cycles_found >= max_cycles_scan:
            break

    # 5. Rapid temporally ordered multi-hop chains (a -> b -> c with 0 <= step2 - step1 <= gap)
    chains_found = 0
    for b in dig.nodes():
        if dig.in_degree(b) == 0 or dig.out_degree(b) == 0:
            continue
        preds = list(dig.predecessors(b))[:10]
        succs = list(dig.successors(b))[:10]
        for a in preds:
            e1_list = list(store.multigraph[a][b].values())
            for c in succs:
                if c == a:
                    continue
                e2_list = list(store.multigraph[b][c].values())
                matched = False
                for e1 in e1_list:
                    for e2 in e2_list:
                        gap = int(e2["step"]) - int(e1["step"])
                        if 0 <= gap <= rapid_gap:
                            tx_ids = [str(e1["tx_id"]), str(e2["tx_id"])]
                            vol = round(float(e1["amount"]) + float(e2["amount"]), 2)
                            patterns.append(
                                PatternCandidate(
                                    pattern_id=f"PAT-CHAIN-{idx:04d}",
                                    pattern_type="rapid_multihop",
                                    involved_accounts=[a, b, c],
                                    supporting_tx_ids=tx_ids,
                                    time_window={
                                        "step_min": int(e1["step"]),
                                        "step_max": int(e2["step"]),
                                    },
                                    pattern_strength=round(1.0 / (gap + 1.0), 3),
                                    evidence_summary=(
                                        f"Chronological 2-hop chain {a} -> {b} -> {c} within "
                                        f"{gap} step(s) (combined amount {vol:,.2f})."
                                    ),
                                    rule_version=rule_ver,
                                )
                            )
                            idx += 1
                            chains_found += 1
                            matched = True
                            break
                    if matched:
                        break
                if chains_found >= 25:
                    break
            if chains_found >= 25:
                break
        if chains_found >= 25:
            break

    # 6. Potential pass-through accounts (high incoming & outgoing volume with balanced ratio)
    pass_found = 0
    for node in dig.nodes():
        in_c = store.node_in_count.get(node, 0)
        out_c = store.node_out_count.get(node, 0)
        if (in_c + out_c) < pass_min_tx or in_c == 0 or out_c == 0:
            continue
        in_v = store.node_in_volume.get(node, 0.0)
        out_v = store.node_out_volume.get(node, 0.0)
        if in_v <= 0.0 or out_v <= 0.0:
            continue
        bal_ratio = min(in_v, out_v) / max(in_v, out_v)
        if bal_ratio >= pass_min_ratio:
            edges_p = [(p, node) for p in list(dig.predecessors(node))[:10]] + [
                (node, s) for s in list(dig.successors(node))[:10]
            ]
            tx_ids, s_min, s_max, vol = _collect_tx_ids_for_edges(store, edges_p)
            patterns.append(
                PatternCandidate(
                    pattern_id=f"PAT-PASS-{idx:04d}",
                    pattern_type="pass_through",
                    involved_accounts=[node],
                    supporting_tx_ids=tx_ids,
                    time_window={"step_min": s_min, "step_max": s_max},
                    pattern_strength=round(float(bal_ratio), 4),
                    evidence_summary=(
                        f"Account {node} passed through {out_v:,.2f} vs incoming {in_v:,.2f} "
                        f"(flow balance ratio {bal_ratio:.2f} across {in_c + out_c} tx)."
                    ),
                    rule_version=rule_ver,
                )
            )
            idx += 1
            pass_found += 1
            if pass_found >= 25:
                break

    # 7. Concentrated dense account networks via Louvain communities on materialized WCCs
    non_triv_comps = sorted(
        [c for c in nx.weakly_connected_components(dig) if dense_min_nodes <= len(c) <= 2000],
        key=len,
        reverse=True,
    )[:100]
    if non_triv_comps:
        non_triv_nodes = [n for comp in non_triv_comps for n in comp]
        sub_u = store.undirected_graph.subgraph(non_triv_nodes).copy()
        comms = nx.community.louvain_communities(
            sub_u, weight="weight", threshold=1e-2, seed=random_seed
        )
        dense_found = 0
        for comm in sorted(comms, key=len, reverse=True):
            if len(comm) < dense_min_nodes:
                continue
            comm_u = store.undirected_graph.subgraph(comm)
            dens = float(nx.density(comm_u))
            if dens >= dense_min_dens:
                comm_d = dig.subgraph(comm)
                tx_ids, s_min, s_max, vol = _collect_tx_ids_for_edges(
                    store, list(comm_d.edges())[:40]
                )
                accs = sorted(comm)[:30]
                patterns.append(
                    PatternCandidate(
                        pattern_id=f"PAT-DENSE-{idx:04d}",
                        pattern_type="dense_community",
                        involved_accounts=accs,
                        supporting_tx_ids=tx_ids,
                        time_window={"step_min": s_min, "step_max": s_max},
                        pattern_strength=round(dens, 4),
                        evidence_summary=(
                            f"Dense account sub-community of {len(comm)} accounts "
                            f"(density={dens:.3f}, sample volume {vol:,.2f})."
                        ),
                        rule_version=rule_ver,
                    )
                )
                idx += 1
                dense_found += 1
                if dense_found >= 20:
                    break

    return patterns


def discover_fraud_ring_candidates(
    store: NetworkXGraphStore,
    patterns: list[PatternCandidate],
    *,
    random_seed: int = 42,
    min_accounts: int = 3,
    max_candidates: int = 20,
) -> list[FraudRingCandidate]:
    """Synthesize SCCs, Louvain communities, and structural pattern hits into ring candidates."""
    dig = store.agg_digraph
    if dig.number_of_nodes() == 0:
        return []

    patterns_by_account: dict[str, set[str]] = {}
    for p in patterns:
        for acc in p.involved_accounts:
            patterns_by_account.setdefault(acc, set()).add(p.pattern_type)

    candidates: list[FraudRingCandidate] = []
    # Check non-trivial SCCs first (highest ring signal), then non-trivial Louvain clusters
    seen_groups: list[set[str]] = []

    raw_groups: list[set[str]] = [
        set(c) for c in nx.strongly_connected_components(dig) if len(c) >= 2
    ]
    non_triv_comps = sorted(
        [c for c in nx.weakly_connected_components(dig) if min_accounts <= len(c) <= 2000],
        key=len,
        reverse=True,
    )[:100]
    if non_triv_comps:
        non_triv_nodes = [n for comp in non_triv_comps for n in comp]
        sub_u = store.undirected_graph.subgraph(non_triv_nodes).copy()
        for comm in nx.community.louvain_communities(
            sub_u, weight="weight", threshold=1e-2, seed=random_seed
        ):
            if len(comm) >= min_accounts:
                raw_groups.append(set(comm))

    cid = 1
    for grp in raw_groups:
        if len(grp) < 2:
            continue
        if any(len(grp & sg) >= max(2, len(grp) // 2) for sg in seen_groups):
            continue
        seen_groups.append(grp)

        sub_d = dig.subgraph(grp)
        sub_u = store.undirected_graph.subgraph(grp)
        dens = round(float(nx.density(sub_u)), 4) if len(grp) > 1 else 0.0
        tx_ids, s_min, s_max, vol = _collect_tx_ids_for_edges(
            store, list(sub_d.edges())[:60], limit=60
        )
        hit_types = sorted({pt for acc in grp for pt in patterns_by_account.get(acc, set())})
        if not hit_types:
            continue

        tx_count = sum(int(sub_d[u][v]["tx_count"]) for u, v in sub_d.edges())
        candidates.append(
            FraudRingCandidate(
                candidate_id=f"RING-{cid:04d}",
                account_count=len(grp),
                supporting_tx_count=tx_count,
                total_volume=vol,
                density=dens,
                structural_patterns=hit_types,
                step_min=s_min,
                step_max=s_max,
                supporting_tx_ids=tx_ids,
                accounts=sorted(grp)[:40],
            )
        )
        cid += 1
        if len(candidates) >= max_candidates:
            break

    candidates.sort(
        key=lambda c: (len(c.structural_patterns), c.supporting_tx_count, c.density),
        reverse=True,
    )
    return candidates
