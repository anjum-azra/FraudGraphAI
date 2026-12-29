"""Temporal MultiDiGraph store and cached historical projections using NetworkX."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Protocol

import networkx as nx


@dataclass
class HistoricalGraphSnapshot:
    """Point-in-time structural summary computed strictly from edges at step < t.

    Distinguishes global/community projections (`agg_digraph`, `undirected_graph`)
    from raw `MultiDiGraph` individual transaction edges.
    """

    snapshot_step: int
    node_count: int
    edge_count: int
    pagerank: dict[str, float] = field(default_factory=dict)
    wcc_size: dict[str, int] = field(default_factory=dict)
    scc_size: dict[str, int] = field(default_factory=dict)
    clustering: dict[str, float] = field(default_factory=dict)
    community_id: dict[str, int] = field(default_factory=dict)
    community_size: dict[str, int] = field(default_factory=dict)


class GraphStore(Protocol):
    """Protocol abstracting NetworkX (lightweight) and future Neo4j (advanced) stores."""

    def add_transaction(
        self,
        *,
        tx_id: str | int,
        step: int,
        tx_type: str,
        amount: float,
        orig: str,
        dest: str,
    ) -> None:
        """Insert a single directed timestamped transaction edge into the graph."""

    def compute_snapshot(self, *, at_step: int, random_seed: int = 42) -> HistoricalGraphSnapshot:
        """Compute structural centrality, component, and community snapshot at step."""

    def get_neighbors(self, account_id: str, *, direction: str = "both") -> set[str]:
        """Return adjacent accounts along incoming, outgoing, or both directions."""


class NetworkXGraphStore:
    """Incremental MultiDiGraph + aggregated projections for fast causal graph analytics.

    Architecture layers:
    1. `multigraph` (`nx.MultiDiGraph`): preserves every individual transaction edge
       keyed by `tx_id` with `(amount, tx_type, step)`.
    2. `agg_digraph` (`nx.DiGraph`): aggregated account-pair edges `(orig, dest)` holding
       `(tx_count, total_amount, last_step, tx_types)` for centrality, SCCs, and path BFS.
    3. `undirected_graph` (`nx.Graph`): symmetric projection for WCCs, clustering,
       common neighbors, and Louvain community detection.
    4. `snapshots`: cached historical snapshots for point-in-time feature consistency.
    """

    def __init__(self, *, max_window_hours: int = 168) -> None:
        self.multigraph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.agg_digraph: nx.DiGraph = nx.DiGraph()
        self.undirected_graph: nx.Graph = nx.Graph()
        self.max_window_hours = max_window_hours

        self.node_in_count: defaultdict[str, int] = defaultdict(int)
        self.node_out_count: defaultdict[str, int] = defaultdict(int)
        self.node_in_volume: defaultdict[str, float] = defaultdict(float)
        self.node_out_volume: defaultdict[str, float] = defaultdict(float)
        self.node_tx_types: defaultdict[str, set[str]] = defaultdict(set)
        self.node_last_step: dict[str, int] = {}
        self.edge_history: deque[tuple[int, str, str, float, str, str]] = deque()
        self.latest_committed_step: int = 0
        self.total_committed_edges: int = 0

    def add_transaction(
        self,
        *,
        tx_id: str | int,
        step: int,
        tx_type: str,
        amount: float,
        orig: str,
        dest: str,
    ) -> None:
        """Append one directed timestamped transaction edge without label attributes."""
        amt = max(float(amount), 0.0)
        s = int(step)
        tid = str(tx_id)

        self.multigraph.add_edge(
            orig,
            dest,
            key=tid,
            tx_id=tid,
            step=s,
            tx_type=tx_type,
            amount=amt,
        )

        if self.agg_digraph.has_edge(orig, dest):
            edata = self.agg_digraph[orig][dest]
            edata["tx_count"] += 1
            edata["total_amount"] += amt
            edata["last_step"] = max(edata["last_step"], s)
            edata["tx_types"].add(tx_type)
        else:
            self.agg_digraph.add_edge(
                orig,
                dest,
                tx_count=1,
                total_amount=amt,
                last_step=s,
                tx_types={tx_type},
            )

        if self.undirected_graph.has_edge(orig, dest):
            self.undirected_graph[orig][dest]["weight"] += amt
            self.undirected_graph[orig][dest]["tx_count"] += 1
        else:
            self.undirected_graph.add_edge(orig, dest, weight=amt, tx_count=1)

        self.node_out_count[orig] += 1
        self.node_in_count[dest] += 1
        self.node_out_volume[orig] += amt
        self.node_in_volume[dest] += amt
        self.node_tx_types[orig].add(tx_type)
        self.node_tx_types[dest].add(tx_type)
        self.node_last_step[orig] = max(self.node_last_step.get(orig, s), s)
        self.node_last_step[dest] = max(self.node_last_step.get(dest, s), s)

        self.edge_history.append((s, orig, dest, amt, tx_type, tid))
        self.latest_committed_step = max(self.latest_committed_step, s)
        self.total_committed_edges += 1

    def commit_step_dataframe(self, step_df: Any) -> None:
        """Commit all transactions in one completed step after feature generation."""
        tx_ids = step_df["tx_id"].to_numpy()
        steps = step_df["step"].to_numpy()
        types = step_df["type"].astype(str).to_numpy()
        amounts = step_df["amount"].to_numpy()
        origs = step_df["nameOrig"].astype(str).to_numpy()
        dests = step_df["nameDest"].astype(str).to_numpy()
        for i in range(len(step_df)):
            self.add_transaction(
                tx_id=str(tx_ids[i]),
                step=int(steps[i]),
                tx_type=str(types[i]),
                amount=float(amounts[i]),
                orig=str(origs[i]),
                dest=str(dests[i]),
            )

    def get_neighbors(self, account_id: str, *, direction: str = "both") -> set[str]:
        """Return adjacent account IDs along incoming, outgoing, or both directions."""
        if account_id not in self.agg_digraph:
            return set()
        if direction == "out":
            return set(self.agg_digraph.successors(account_id))
        if direction == "in":
            return set(self.agg_digraph.predecessors(account_id))
        return set(self.undirected_graph.neighbors(account_id))

    def compute_snapshot(self, *, at_step: int, random_seed: int = 42) -> HistoricalGraphSnapshot:
        """Compute structural centrality, WCC/SCC sizes, clustering, and Louvain communities."""
        if self.agg_digraph.number_of_nodes() == 0:
            return HistoricalGraphSnapshot(snapshot_step=at_step, node_count=0, edge_count=0)

        # PageRank on aggregated weighted directed graph (fast bounded power iteration)
        pr: dict[str, float] = nx.pagerank(
            self.agg_digraph,
            alpha=0.85,
            max_iter=25,
            tol=1e-3,
            weight="total_amount",
        )

        # Weakly & Strongly Connected Components in O(V + E)
        wcc_size: dict[str, int] = {}
        louvain_comps: list[set[str]] = []
        for comp in nx.weakly_connected_components(self.agg_digraph):
            sz = len(comp)
            for node in comp:
                wcc_size[node] = sz
            if 4 <= sz <= 2000 and len(louvain_comps) < 200:
                louvain_comps.append(comp)

        scc_size: dict[str, int] = {}
        for comp in nx.strongly_connected_components(self.agg_digraph):
            sz = len(comp)
            for node in comp:
                scc_size[node] = sz

        # Local clustering for nodes with 2 <= degree <= 50 using direct adjacency lookups
        adj = self.undirected_graph._adj
        clustering: dict[str, float] = {}
        for node, nbr_map in adj.items():
            k = len(nbr_map)
            if 2 <= k <= 50:
                nbr_list = list(nbr_map.keys())
                links = 0
                for idx_a in range(k):
                    na_adj = adj[nbr_list[idx_a]]
                    for idx_b in range(idx_a + 1, k):
                        if nbr_list[idx_b] in na_adj:
                            links += 1
                clustering[node] = float(2.0 * links / (k * (k - 1)))

        # Louvain community detection on materialized compact non-trivial WCCs
        community_id: dict[str, int] = {}
        community_size: dict[str, int] = {}
        cid = 1
        for comp in louvain_comps:
            sub_u = self.undirected_graph.subgraph(comp).copy()
            communities = nx.community.louvain_communities(
                sub_u, weight="weight", threshold=1e-2, seed=random_seed, resolution=1.0
            )
            for comm in communities:
                csz = len(comm)
                for node in comm:
                    community_id[node] = cid
                    community_size[node] = csz
                cid += 1

        return HistoricalGraphSnapshot(
            snapshot_step=at_step,
            node_count=self.agg_digraph.number_of_nodes(),
            edge_count=self.total_committed_edges,
            pagerank=pr,
            wcc_size=wcc_size,
            scc_size=scc_size,
            clustering=clustering,
            community_id=community_id,
            community_size=community_size,
        )

    def window_projection(self, *, min_step: int, max_step_inclusive: int) -> nx.MultiDiGraph:
        """Build a bounded MultiDiGraph over edges in [min_step, max_step_inclusive]."""
        sub = nx.MultiDiGraph()
        for s, orig, dest, amt, tx_type, tid in self.edge_history:
            if min_step <= s <= max_step_inclusive:
                sub.add_edge(orig, dest, key=tid, tx_id=tid, step=s, tx_type=tx_type, amount=amt)
        return sub
