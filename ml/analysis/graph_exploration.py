"""Memory-bounded lightweight graph exploration using NetworkX MultiDiGraph."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def build_transaction_multidigraph(
    df: pd.DataFrame,
    *,
    max_edges: int = 25_000,
    max_steps: int | None = 24,
) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
    """Construct a memory-bounded directed MultiDiGraph preserving parallel edges."""
    working = df.sort_values(by="step", kind="mergesort")
    sampling_note = "All provided rows included"

    if max_steps is not None and not working.empty:
        min_step = int(working["step"].min())
        cutoff_step = min_step + max_steps - 1
        step_filtered = working[working["step"] <= cutoff_step]
        if len(step_filtered) >= 10:
            working = step_filtered
            sampling_note = f"Contiguous steps {min_step}..{cutoff_step}"

    if len(working) > max_edges:
        working = working.iloc[:max_edges].copy()
        sampling_note = f"{sampling_note}; capped at first {max_edges:,} edges for bounded memory"

    graph = nx.MultiDiGraph()
    for row in working.itertuples(index=False):
        orig = str(row.nameOrig)
        dest = str(row.nameDest)
        graph.add_node(orig, account_prefix=orig[0] if orig else "U")
        graph.add_node(dest, account_prefix=dest[0] if dest else "U")
        graph.add_edge(
            orig,
            dest,
            amount=float(row.amount),
            tx_type=str(row.type),
            step=int(row.step),
            is_fraud=int(row.isFraud),
        )

    meta = {
        "edges_loaded": int(graph.number_of_edges()),
        "nodes_loaded": int(graph.number_of_nodes()),
        "sampling_method": sampling_note,
    }
    return graph, meta


def analyze_graph_structure(
    graph: nx.MultiDiGraph,
    sampling_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute node/edge counts, unique relationships, degree distributions, and components."""
    n_nodes = int(graph.number_of_nodes())
    n_edges = int(graph.number_of_edges())

    unique_pairs = {(u, v) for u, v in graph.edges()}
    in_degrees = np.array([deg for _, deg in graph.in_degree()], dtype="int64")
    out_degrees = np.array([deg for _, deg in graph.out_degree()], dtype="int64")

    def _deg_summary(arr: np.ndarray) -> dict[str, float]:
        if len(arr) == 0:
            return {"min": 0.0, "median": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
        return {
            "min": float(arr.min()),
            "median": float(np.median(arr)),
            "mean": round(float(arr.mean()), 4),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "max": float(arr.max()),
        }

    top_in = sorted(graph.in_degree(), key=lambda x: x[1], reverse=True)[:10]
    top_out = sorted(graph.out_degree(), key=lambda x: x[1], reverse=True)[:10]

    wcc_sizes = sorted((len(c) for c in nx.weakly_connected_components(graph)), reverse=True)
    largest_wcc = wcc_sizes[0] if wcc_sizes else 0

    return {
        "sampling": sampling_meta,
        "unique_nodes": n_nodes,
        "transaction_edges": n_edges,
        "unique_account_relationships": len(unique_pairs),
        "repeated_relationship_edges": n_edges - len(unique_pairs),
        "in_degree_distribution": _deg_summary(in_degrees),
        "out_degree_distribution": _deg_summary(out_degrees),
        "top_in_degree_accounts": [{"account": acc, "in_degree": int(d)} for acc, d in top_in],
        "top_out_degree_accounts": [{"account": acc, "out_degree": int(d)} for acc, d in top_out],
        "weakly_connected_components_count": len(wcc_sizes),
        "largest_wcc_size": int(largest_wcc),
        "interpretation_note": (
            "High degree centrality often reflects legitimate merchant or settlement hubs, "
            "not automatic fraud. Multi-hop and temporal patterns are evaluated in later modules."
        ),
    }


def render_graph_visualizations(
    graph: nx.MultiDiGraph,
    figures_dir: Path,
    dataset_tag: str,
) -> tuple[Path, Path]:
    """Generate small interpretable account network plot (#14) and degree distribution (#15)."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 14. Small interpretable account transaction network
    net_path = figures_dir / "14_account_network_sample.png"
    fig, ax = plt.subplots(figsize=(9, 6))
    if graph.number_of_nodes() > 0:
        # Pick a connected hub neighborhood capped at <= 30 nodes
        fraud_nodes = [u for u, _, data in graph.edges(data=True) if data.get("is_fraud") == 1]
        seed = fraud_nodes[0] if fraud_nodes else max(graph.degree(), key=lambda x: x[1])[0]
        undirected = graph.to_undirected()
        ego = nx.ego_graph(undirected, seed, radius=2)
        sub_nodes = list(ego.nodes())[:30]
        subgraph = graph.subgraph(sub_nodes)

        pos = nx.spring_layout(subgraph, seed=42)
        node_colors = ["#f59e0b" if str(n).startswith("M") else "#38bdf8" for n in subgraph.nodes()]
        edge_colors = [
            "#ef4444" if data.get("is_fraud") == 1 else "#64748b"
            for _, _, data in subgraph.edges(data=True)
        ]
        nx.draw_networkx_nodes(
            subgraph, pos, node_color=node_colors, node_size=260, alpha=0.9, ax=ax
        )
        nx.draw_networkx_edges(
            subgraph,
            pos,
            edge_color=edge_colors,
            arrows=True,
            alpha=0.75,
            width=1.4,
            ax=ax,
        )
        labels = {n: str(n)[:8] for n in list(subgraph.nodes())[:12]}
        nx.draw_networkx_labels(subgraph, pos, labels=labels, font_size=7, ax=ax)
        ax.set_title(
            f"Sample 2-Hop Account Transaction Network (Seed: {str(seed)[:10]})\n{dataset_tag}",
            fontsize=11,
        )
    else:
        ax.text(0.5, 0.5, "No edges available", ha="center", va="center")
        ax.set_title(f"Sample Account Transaction Network\n{dataset_tag}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(net_path, dpi=150)
    plt.close(fig)

    # 15. Graph degree distribution
    deg_path = figures_dir / "15_graph_degree_distribution.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    in_degs = [d for _, d in graph.in_degree() if d > 0]
    out_degs = [d for _, d in graph.out_degree() if d > 0]
    if in_degs or out_degs:
        if in_degs:
            vals, counts = np.unique(in_degs, return_counts=True)
            ax.loglog(vals, counts, "o-", label="In-Degree", color="#38bdf8", markersize=4)
        if out_degs:
            vals, counts = np.unique(out_degs, return_counts=True)
            ax.loglog(vals, counts, "s-", label="Out-Degree", color="#f59e0b", markersize=4)
        ax.legend()
    ax.set_title(f"Graph In-Degree & Out-Degree Distribution (Log-Log)\n{dataset_tag}")
    ax.set_xlabel("Degree (Number of Directed Edges)")
    ax.set_ylabel("Account Node Count")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(deg_path, dpi=150)
    plt.close(fig)

    return net_path, deg_path


def run_graph_exploration(
    df: pd.DataFrame,
    *,
    eda_dir: str | Path,
    figures_dir: str | Path,
    max_edges: int = 25_000,
    max_steps: int | None = 24,
    dataset_tag: str = "PaySim (Simulated)",
) -> dict[str, Any]:
    """Execute lightweight graph exploration and persist JSON + visualizations."""
    graph, sampling_meta = build_transaction_multidigraph(
        df, max_edges=max_edges, max_steps=max_steps
    )
    summary = analyze_graph_structure(graph, sampling_meta)
    net_path, deg_path = render_graph_visualizations(graph, Path(figures_dir), dataset_tag)
    summary["visualizations"] = [str(net_path), str(deg_path)]

    eda_out = Path(eda_dir)
    eda_out.mkdir(parents=True, exist_ok=True)
    out_json = eda_out / "graph_exploration.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
