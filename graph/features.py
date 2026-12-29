"""Point-in-time leakage-safe graph feature engineering and feature registry."""

from __future__ import annotations

from itertools import islice
from typing import Any

import numpy as np
import pandas as pd

from graph.store import HistoricalGraphSnapshot, NetworkXGraphStore

GRAPH_FEATURE_NAMES: tuple[str, ...] = (
    # Node-level (12)
    "orig_graph_in_degree",
    "orig_graph_out_degree",
    "orig_graph_total_degree",
    "orig_weighted_in_volume",
    "orig_weighted_out_volume",
    "orig_in_to_out_activity_ratio",
    "dest_graph_in_degree",
    "dest_graph_out_degree",
    "dest_graph_total_degree",
    "dest_weighted_in_volume",
    "dest_weighted_out_volume",
    "graph_reciprocal_relationship_count",
    # Network & snapshot-level (9)
    "orig_pagerank",
    "dest_pagerank",
    "orig_wcc_size",
    "dest_wcc_size",
    "orig_scc_size",
    "dest_scc_size",
    "orig_local_clustering",
    "orig_community_size",
    "dest_community_size",
    "local_neighborhood_density",
    "graph_snapshot_age_steps",
    "graph_missing_history_flag",
    # Relationship-level (6)
    "shared_counterparties_count",
    "jaccard_neighbor_similarity",
    "reciprocal_tx_exists_flag",
    "historical_indirect_2hop_flag",
    "cycle_closing_potential_flag",
    "historical_shortest_path_bounded",
)


def build_graph_feature_registry() -> list[dict[str, Any]]:
    """Return formal Module 6 graph feature metadata matching Module 3 registry schema."""
    entries: list[dict[str, Any]] = []
    for name in GRAPH_FEATURE_NAMES:
        if name.startswith(
            (
                "orig_graph_",
                "orig_weighted_",
                "orig_in_to_",
                "dest_graph_",
                "dest_weighted_",
                "graph_reciprocal_",
            )
        ):
            cat = "graph_node"
        elif name in {
            "shared_counterparties_count",
            "jaccard_neighbor_similarity",
            "reciprocal_tx_exists_flag",
            "historical_indirect_2hop_flag",
            "cycle_closing_potential_flag",
            "historical_shortest_path_bounded",
        }:
            cat = "graph_relationship"
        else:
            cat = "graph_network"

        entries.append(
            {
                "name": name,
                "category": cat,
                "description": (
                    f"Point-in-time historical graph signal ({name}) computed from step < t."
                ),
                "formula": f"Derived from MultiDiGraph/projections strictly before step t ({cat}).",
                "dtype": "float32",
                "historical_window": "strictly_earlier_steps (< t)",
                "prediction_time_available": True,
                "leakage_risk": "none_causal_strict_pre_tx",
                "version": "v1_graph",
            }
        )
    return entries


class GraphFeatureExtractor:
    """Computes leakage-safe graph features incrementally per chronological step."""

    def __init__(
        self,
        *,
        snapshot_interval_steps: int = 1,
        hub_neighbor_cap: int = 50,
        random_seed: int = 42,
    ) -> None:
        self.snapshot_interval_steps = max(1, int(snapshot_interval_steps))
        self.hub_neighbor_cap = max(10, int(hub_neighbor_cap))
        self.random_seed = int(random_seed)
        self.cached_snapshot: HistoricalGraphSnapshot | None = None

    def _local_density(self, store: NetworkXGraphStore, node: str) -> float:
        """Compute bounded 1-hop undirected ego density using direct adjacency lookups."""
        adj = store.undirected_graph._adj
        if node not in adj:
            return 0.0
        nbrs = list(adj[node].keys())
        k = len(nbrs)
        if k < 2:
            return 0.0
        if k > self.hub_neighbor_cap:
            nbrs = nbrs[: self.hub_neighbor_cap]
            k = len(nbrs)
        links = 0
        for i in range(k):
            na_adj = adj[nbrs[i]]
            for j in range(i + 1, k):
                if nbrs[j] in na_adj:
                    links += 1
        possible = k * (k - 1) / 2.0
        return float(links / possible) if possible > 0 else 0.0

    def _bounded_shortest_path_and_flags(
        self,
        store: NetworkXGraphStore,
        orig: str,
        dest: str,
    ) -> tuple[float, float, float]:
        """Compute 2-hop indirect flag, <=3 cycle-closing flag, and <=3 shortest path length."""
        dig = store.agg_digraph
        if orig not in dig or dest not in dig:
            return 0.0, 0.0, -1.0

        # 1. Direct or 2-hop / 3-hop path orig -> ... -> dest
        if dig.has_edge(orig, dest):
            shortest = 1.0
            indirect_2 = 0.0
        else:
            out_orig = list(islice(dig.successors(orig), self.hub_neighbor_cap))
            in_dest = set(islice(dig.predecessors(dest), self.hub_neighbor_cap))
            if any(w in in_dest for w in out_orig):
                shortest = 2.0
                indirect_2 = 1.0
            else:
                # Check 3-hop: orig -> w1 -> w2 -> dest
                found_3 = False
                for w1 in out_orig:
                    for w2 in islice(dig.successors(w1), self.hub_neighbor_cap):
                        if w2 in in_dest:
                            found_3 = True
                            break
                    if found_3:
                        break
                shortest = 3.0 if found_3 else -1.0
                indirect_2 = 0.0

        # Check 2-hop indirect even if direct edge exists
        if indirect_2 == 0.0 and dig.has_edge(orig, dest):
            out_orig = list(islice(dig.successors(orig), self.hub_neighbor_cap))
            in_dest = set(islice(dig.predecessors(dest), self.hub_neighbor_cap))
            if any(w in in_dest for w in out_orig):
                indirect_2 = 1.0

        # 2. Cycle-closing potential: dest -> orig (1 hop) or dest -> w -> orig (2 hops)
        cycle_close = 0.0
        if dig.has_edge(dest, orig):
            cycle_close = 1.0
        else:
            out_dest = list(islice(dig.successors(dest), self.hub_neighbor_cap))
            in_orig = set(islice(dig.predecessors(orig), self.hub_neighbor_cap))
            if any(w in in_orig for w in out_dest):
                cycle_close = 1.0

        return indirect_2, cycle_close, shortest

    def extract_single_transaction(
        self,
        *,
        store: NetworkXGraphStore,
        snapshot: HistoricalGraphSnapshot,
        step: int,
        orig: str,
        dest: str,
    ) -> dict[str, float]:
        """Extract causal graph features for one transaction using strictly < step state."""
        dig = store.agg_digraph
        u_graph = store.undirected_graph

        orig_known = orig in dig
        dest_known = dest in dig

        o_in_deg = float(dig.in_degree(orig)) if orig_known else 0.0
        o_out_deg = float(dig.out_degree(orig)) if orig_known else 0.0
        o_tot_deg = o_in_deg + o_out_deg
        o_in_vol = float(store.node_in_volume.get(orig, 0.0))
        o_out_vol = float(store.node_out_volume.get(orig, 0.0))
        o_ratio = float(o_in_deg / (o_out_deg + 1.0))

        d_in_deg = float(dig.in_degree(dest)) if dest_known else 0.0
        d_out_deg = float(dig.out_degree(dest)) if dest_known else 0.0
        d_tot_deg = d_in_deg + d_out_deg
        d_in_vol = float(store.node_in_volume.get(dest, 0.0))
        d_out_vol = float(store.node_out_volume.get(dest, 0.0))

        # Count reciprocal counterparties of origin
        o_recip = 0
        if orig_known:
            o_succ = set(islice(dig.successors(orig), self.hub_neighbor_cap))
            o_pred = set(islice(dig.predecessors(orig), self.hub_neighbor_cap))
            o_recip = len(o_succ & o_pred)

        # Network & snapshot features
        o_pr = float(snapshot.pagerank.get(orig, 0.0))
        d_pr = float(snapshot.pagerank.get(dest, 0.0))
        o_wcc = float(snapshot.wcc_size.get(orig, 1))
        d_wcc = float(snapshot.wcc_size.get(dest, 1))
        o_scc = float(snapshot.scc_size.get(orig, 1))
        d_scc = float(snapshot.scc_size.get(dest, 1))
        o_clust = float(snapshot.clustering.get(orig, 0.0))
        o_comm = float(snapshot.community_size.get(orig, o_wcc))
        d_comm = float(snapshot.community_size.get(dest, d_wcc))
        density = self._local_density(store, orig)
        snap_age = float(max(0, int(step) - snapshot.snapshot_step))
        missing_hist = 1.0 if (not orig_known and not dest_known) else 0.0

        # Relationship features
        if orig in u_graph and dest in u_graph:
            n_u = set(islice(u_graph.neighbors(orig), self.hub_neighbor_cap))
            n_v = set(islice(u_graph.neighbors(dest), self.hub_neighbor_cap))
            shared = len(n_u & n_v)
            union_sz = len(n_u | n_v)
            jaccard = float(shared / union_sz) if union_sz > 0 else 0.0
        else:
            shared = 0
            jaccard = 0.0

        recip_exists = 1.0 if (orig_known and dest_known and dig.has_edge(dest, orig)) else 0.0
        indirect_2, cycle_close, shortest = self._bounded_shortest_path_and_flags(store, orig, dest)

        return {
            "orig_graph_in_degree": o_in_deg,
            "orig_graph_out_degree": o_out_deg,
            "orig_graph_total_degree": o_tot_deg,
            "orig_weighted_in_volume": o_in_vol,
            "orig_weighted_out_volume": o_out_vol,
            "orig_in_to_out_activity_ratio": o_ratio,
            "dest_graph_in_degree": d_in_deg,
            "dest_graph_out_degree": d_out_deg,
            "dest_graph_total_degree": d_tot_deg,
            "dest_weighted_in_volume": d_in_vol,
            "dest_weighted_out_volume": d_out_vol,
            "graph_reciprocal_relationship_count": float(o_recip),
            "orig_pagerank": o_pr,
            "dest_pagerank": d_pr,
            "orig_wcc_size": o_wcc,
            "dest_wcc_size": d_wcc,
            "orig_scc_size": o_scc,
            "dest_scc_size": d_scc,
            "orig_local_clustering": o_clust,
            "orig_community_size": o_comm,
            "dest_community_size": d_comm,
            "local_neighborhood_density": density,
            "graph_snapshot_age_steps": snap_age,
            "graph_missing_history_flag": missing_hist,
            "shared_counterparties_count": float(shared),
            "jaccard_neighbor_similarity": jaccard,
            "reciprocal_tx_exists_flag": recip_exists,
            "historical_indirect_2hop_flag": indirect_2,
            "cycle_closing_potential_flag": cycle_close,
            "historical_shortest_path_bounded": shortest,
        }

    def transform_dataframe_chronologically(
        self,
        raw_df: pd.DataFrame,
        *,
        store: NetworkXGraphStore | None = None,
    ) -> tuple[pd.DataFrame, NetworkXGraphStore, dict[str, Any]]:
        """Process raw transactions step-by-step chronologically, computing graph features < t."""
        active_store = store if store is not None else NetworkXGraphStore()
        if raw_df.empty:
            empty = pd.DataFrame(columns=list(GRAPH_FEATURE_NAMES))
            return empty, active_store, {"snapshots_computed": 0, "step_timings": []}

        step_rows: list[pd.DataFrame] = []
        snapshots_computed = 0
        last_snap_step = -999999

        # Sort by step groups cleanly; all transactions in step t see identical graph < t
        for step_val, step_df in raw_df.groupby("step", sort=True):
            s = int(step_val)
            if self.cached_snapshot is None or (s - last_snap_step) >= self.snapshot_interval_steps:
                self.cached_snapshot = active_store.compute_snapshot(
                    at_step=max(0, s - 1),
                    random_seed=self.random_seed,
                )
                last_snap_step = s
                snapshots_computed += 1

            snap = self.cached_snapshot
            origs = step_df["nameOrig"].astype(str).to_numpy()
            dests = step_df["nameDest"].astype(str).to_numpy()
            recs = [
                self.extract_single_transaction(
                    store=active_store,
                    snapshot=snap,
                    step=s,
                    orig=str(origs[i]),
                    dest=str(dests[i]),
                )
                for i in range(len(step_df))
            ]
            step_feat_df = pd.DataFrame(
                recs, columns=list(GRAPH_FEATURE_NAMES), index=step_df.index
            )
            step_rows.append(step_feat_df)

            # Commit step transactions ONLY AFTER all step-t graph features are computed
            active_store.commit_step_dataframe(step_df)
            if len(raw_df) >= 10000:
                print(
                    f"[Module 6] Step {s}: {len(step_df)} tx scored "
                    f"(nodes={active_store.agg_digraph.number_of_nodes()})",
                    flush=True,
                )

        out = pd.concat(step_rows, axis=0).reindex(raw_df.index)
        for col in out.columns:
            out[col] = out[col].astype(np.float32)

        stats = {
            "snapshots_computed": snapshots_computed,
            "final_nodes": active_store.agg_digraph.number_of_nodes(),
            "final_agg_edges": active_store.agg_digraph.number_of_edges(),
            "final_multi_edges": active_store.total_committed_edges,
        }
        return out[list(GRAPH_FEATURE_NAMES)], active_store, stats
