"""End-to-end Module 6 temporal graph intelligence, pattern testing, and ML comparison."""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graph.features import (  # noqa: E402
    GRAPH_FEATURE_NAMES,
    GraphFeatureExtractor,
    build_graph_feature_registry,
)
from graph.investigation import investigate_account_neighborhood  # noqa: E402
from graph.patterns import (  # noqa: E402
    detect_suspicious_patterns,
    discover_fraud_ring_candidates,
)
from graph.store import NetworkXGraphStore  # noqa: E402
from ml.models.data_loader import (  # noqa: E402
    FORBIDDEN_INPUT_COLUMNS,
    get_group_columns,
    load_feature_splits,
    load_model_config,
)
from ml.models.metrics import compute_classification_metrics  # noqa: E402
from ml.models.thresholding import optimize_decision_threshold  # noqa: E402
from ml.models.trainers import save_model_artifact, train_candidate_model  # noqa: E402


def run_synthetic_graph_pattern_suite(
    *,
    pattern_cfg: dict[str, Any] | None = None,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate pattern detectors on deterministic synthetic injected graph topologies.

    Strictly separated from real PaySim evaluation; verifies detector recall/precision
    on known fan-in, fan-out, circular 3-cycle, rapid multi-hop, reciprocal, and dense structures.
    """
    t0 = time.perf_counter()
    store = NetworkXGraphStore()
    tx_seq = 1

    def _add(orig: str, dest: str, step: int, amt: float, tx_type: str = "TRANSFER") -> None:
        nonlocal tx_seq
        store.add_transaction(
            tx_id=tx_seq, step=step, tx_type=tx_type, amount=amt, orig=orig, dest=dest
        )
        tx_seq += 1

    # 1. Normal disconnected baseline transactions (should NOT trigger ring/fan patterns)
    for i in range(4):
        _add(f"NORM_O_{i}", f"NORM_D_{i}", step=1, amt=120.0, tx_type="PAYMENT")

    # 2. Fan-in into FANIN_HUB (5 unique senders)
    for i in range(5):
        _add(f"FANIN_S_{i}", "FANIN_HUB", step=2, amt=5000.0)

    # 3. Fan-out from FANOUT_HUB (5 unique receivers)
    for i in range(5):
        _add("FANOUT_HUB", f"FANOUT_R_{i}", step=2, amt=4500.0)

    # 4. Circular 3-cycle: CYC_A -> CYC_B -> CYC_C -> CYC_A
    _add("CYC_A", "CYC_B", step=3, amt=15000.0)
    _add("CYC_B", "CYC_C", step=3, amt=14800.0)
    _add("CYC_C", "CYC_A", step=4, amt=14500.0)

    # 5. Rapid ordered multi-hop chain: CHAIN_1 -> CHAIN_2 -> CHAIN_3 within 1 step
    _add("CHAIN_1", "CHAIN_2", step=5, amt=9000.0)
    _add("CHAIN_2", "CHAIN_3", step=5, amt=8800.0)

    # 5b. Dedicated pass-through account (2 incoming + 2 outgoing >= pass_min_tx=4)
    _add("PASS_IN_1", "PASS_HUB", step=5, amt=10000.0)
    _add("PASS_IN_2", "PASS_HUB", step=5, amt=10000.0)
    _add("PASS_HUB", "PASS_OUT_1", step=5, amt=9800.0)
    _add("PASS_HUB", "PASS_OUT_2", step=5, amt=9800.0)

    # 6. Reciprocal pair (4 alternating transfers)
    _add("REC_A", "REC_B", step=6, amt=7000.0)
    _add("REC_B", "REC_A", step=6, amt=6900.0)
    _add("REC_A", "REC_B", step=7, amt=7100.0)

    # 7. Dense 4-node community (complete K4 undirected pairs)
    dense_nodes = ["DENSE_1", "DENSE_2", "DENSE_3", "DENSE_4"]
    for i, u in enumerate(dense_nodes):
        for v in dense_nodes[i + 1 :]:
            _add(u, v, step=8, amt=3000.0)

    patterns = detect_suspicious_patterns(store, cfg=pattern_cfg, random_seed=random_seed)
    rings = discover_fraud_ring_candidates(store, patterns, random_seed=random_seed)

    by_type: dict[str, list[Any]] = {}
    for p in patterns:
        by_type.setdefault(p.pattern_type, []).append(p)

    checks = [
        ("fan_in", any("FANIN_HUB" in p.involved_accounts for p in by_type.get("fan_in", []))),
        ("fan_out", any("FANOUT_HUB" in p.involved_accounts for p in by_type.get("fan_out", []))),
        (
            "circular_transfer",
            any(
                {"CYC_A", "CYC_B", "CYC_C"}.issubset(set(p.involved_accounts))
                for p in by_type.get("circular_transfer", [])
            ),
        ),
        (
            "rapid_multihop",
            any(
                {"CHAIN_1", "CHAIN_2", "CHAIN_3"}.issubset(set(p.involved_accounts))
                for p in by_type.get("rapid_multihop", [])
            ),
        ),
        (
            "reciprocal",
            any(
                {"REC_A", "REC_B"}.issubset(set(p.involved_accounts))
                for p in by_type.get("reciprocal", [])
            ),
        ),
        (
            "dense_community",
            any(
                set(dense_nodes).issubset(set(p.involved_accounts))
                for p in by_type.get("dense_community", [])
            ),
        ),
        (
            "pass_through",
            any("PASS_HUB" in p.involved_accounts for p in by_type.get("pass_through", [])),
        ),
    ]

    normal_false_hits = sum(
        1 for p in patterns if any(acc.startswith("NORM_") for acc in p.involved_accounts)
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "is_synthetic": True,
        "disclaimer": (
            "Synthetic pattern test suite kept strictly separate from PaySim dataset metrics; "
            "verifies structural detector logic only."
        ),
        "expected_patterns": len(checks),
        "correctly_detected": sum(1 for _, ok in checks if ok),
        "missed_patterns": [name for name, ok in checks if not ok],
        "incorrect_normal_detections": normal_false_hits,
        "total_patterns_emitted": len(patterns),
        "rings_discovered": len(rings),
        "execution_time_ms": elapsed_ms,
        "scenario_checks": [{"pattern": name, "detected": ok} for name, ok in checks],
    }


def _render_graph_visualizations(
    *,
    figures_dir: Path,
    store: NetworkXGraphStore,
    patterns: list[Any],
    rings: list[Any],
    ablation_rows: list[dict[str, Any]],
    synth_report: dict[str, Any],
    benchmarks: dict[str, Any],
) -> list[str]:
    """Render 8 experiment-derived Module 6 visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        p = figures_dir / name
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # 1. Degree distribution (sample / full aggregated digraph)
    degs = np.array([d for _, d in store.agg_digraph.degree()], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(np.clip(degs, 1, 50), bins=25, color="#2563eb", edgecolor="#0f172a")
    ax.set_yscale("log")
    ax.set_title("Account Degree Distribution (Aggregated DiGraph, Clipped at 50)")
    ax.set_xlabel("Total Unique Counterparty Degree")
    ax.set_ylabel("Account Count (Log)")
    _save(fig, "01_graph_degree_distribution.png")

    # 2. Connected component size distribution
    wcc_sizes = sorted(
        [len(c) for c in nx.weakly_connected_components(store.agg_digraph)], reverse=True
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(np.clip(wcc_sizes, 1, 100), bins=25, color="#0ea5e9", edgecolor="#0f172a")
    ax.set_yscale("log")
    ax.set_title("Weakly Connected Component Size Distribution (Clipped at 100)")
    ax.set_xlabel("Component Node Count")
    ax.set_ylabel("Component Count (Log)")
    _save(fig, "02_component_size_distribution.png")

    # 3. Suspicious pattern counts
    pat_counts: dict[str, int] = {}
    for p in patterns:
        pat_counts[p.pattern_type] = pat_counts.get(p.pattern_type, 0) + 1
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    if pat_counts:
        ax.barh(list(pat_counts.keys()), list(pat_counts.values()), color="#f59e0b")
    else:
        ax.text(0.5, 0.5, "No patterns detected", ha="center", va="center")
    ax.set_title("Detected Structural Pattern Candidates on PaySim Lightweight")
    ax.set_xlabel("Candidate Count (Capped per Rule)")
    _save(fig, "03_suspicious_pattern_counts.png")

    # 4. Fraud ring candidates summary (account count vs density)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if rings:
        ax.scatter(
            [r.account_count for r in rings],
            [r.density for r in rings],
            s=[min(300, max(30, r.supporting_tx_count * 4)) for r in rings],
            alpha=0.75,
            color="#dc2626",
        )
        ax.set_xlabel("Candidate Accounts")
        ax.set_ylabel("Subgraph Undirected Density")
    else:
        ax.text(0.5, 0.5, "No ring candidates meeting criteria", ha="center", va="center")
    ax.set_title("Potential Fraud Ring Candidates (PaySim Structural Clusters)")
    _save(fig, "04_fraud_ring_candidates_summary.png")

    # 5. Graph-enhanced ML comparison: Validation PR-AUC & ROC-AUC
    fig, ax = plt.subplots(figsize=(9, 4.8))
    exp_names = [r["experiment"] for r in ablation_rows]
    x = np.arange(len(exp_names))
    w = 0.36
    ax.bar(
        x - w / 2,
        [r["validation_metrics"]["pr_auc"] for r in ablation_rows],
        w,
        label="Val PR-AUC",
        color="#2563eb",
    )
    ax.bar(
        x + w / 2,
        [r["validation_metrics"]["roc_auc"] for r in ablation_rows],
        w,
        label="Val ROC-AUC",
        color="#10b981",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, rotation=16, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Graph-Enhanced ML Comparison (Experiments A-D, Validation Split)")
    ax.set_ylabel("Score")
    ax.legend()
    _save(fig, "05_graph_ablation_pr_roc_auc.png")

    # 6. Graph-enhanced ML comparison: Precision / Recall / F1 (Validation)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    w2 = 0.25
    ax.bar(
        x - w2,
        [r["validation_metrics"]["precision"] for r in ablation_rows],
        w2,
        label="Precision",
        color="#3b82f6",
    )
    ax.bar(
        x,
        [r["validation_metrics"]["recall"] for r in ablation_rows],
        w2,
        label="Recall",
        color="#f43f5e",
    )
    ax.bar(
        x + w2,
        [r["validation_metrics"]["f1_score"] for r in ablation_rows],
        w2,
        label="F1",
        color="#10b981",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, rotation=16, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Graph-Enhanced ML Precision, Recall & F1 (Validation Split)")
    ax.legend()
    _save(fig, "06_graph_ablation_precision_recall_f1.png")

    # 7. Synthetic pattern detection validation
    fig, ax = plt.subplots(figsize=(8, 4.2))
    checks = synth_report["scenario_checks"]
    ax.barh(
        [c["pattern"] for c in checks],
        [1 if c["detected"] else 0 for c in checks],
        color=["#10b981" if c["detected"] else "#dc2626" for c in checks],
    )
    ax.set_xlim(0, 1.2)
    ax.set_title(
        f"Synthetic Graph Pattern Suite "
        f"({synth_report['correctly_detected']}/{synth_report['expected_patterns']} Passed)"
    )
    ax.set_xlabel("Detected (1 = Pass, 0 = Miss)")
    _save(fig, "07_synthetic_pattern_validation.png")

    # 8. Graph benchmarks & query latency
    fig, ax = plt.subplots(figsize=(8, 4.2))
    stage_names = [
        "Graph + Feature Build (s)",
        "Pattern + Ring Scan (s)",
        "Graph ML Experiments (s)",
        "Avg Query Latency (ms / 1000)",
    ]
    stage_vals = [
        benchmarks["graph_feature_build_seconds"],
        benchmarks["pattern_detection_seconds"],
        benchmarks["ml_experiments_seconds"],
        benchmarks["sample_investigation_latency_ms"] / 1000.0,
    ]
    ax.barh(stage_names, stage_vals, color="#0284c7")
    ax.set_title("Module 6 Graph Execution & Query Benchmarks (Lightweight CPU)")
    ax.set_xlabel("Seconds")
    _save(fig, "08_graph_benchmarks_and_latency.png")

    return saved


def run_module6_graph_pipeline(
    *,
    config_path: str | Path = "configs/graph.yaml",
    root_dir: str | Path = ".",
) -> dict[str, Any]:
    """Execute complete Module 6 temporal graph intelligence and ML ablation pipeline."""
    root = Path(root_dir)
    cfg = load_model_config(root / config_path)
    paths = cfg["paths"]
    seed = int(cfg["random_seed"])
    temp_cfg = cfg["temporal"]
    pat_cfg = cfg["patterns"]
    ml_cfg = cfg["ml_comparison"]

    graph_dir = root / paths["graph_dir"]
    g_feat_dir = root / paths["graph_features_dir"]
    g_models_dir = root / paths["graph_models_dir"]
    reports_dir = root / paths["reports_dir"]
    figures_dir = root / paths["figures_dir"]
    for d in (graph_dir, g_feat_dir, g_models_dir, reports_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Load Module 3 feature matrices + raw chronological transaction tables (preserving IDs)
    m3_splits = load_feature_splits(
        feature_manifest_path=paths["feature_manifest"],
        feature_registry_path=paths["feature_registry"],
        preprocessing_path=paths["preprocessing_pipeline"],
        root_dir=root,
        include_unscaled=True,
    )
    raw_train = pd.read_parquet(root / paths["raw_train"], engine="pyarrow")
    raw_val = pd.read_parquet(root / paths["raw_val"], engine="pyarrow")
    raw_test = pd.read_parquet(root / paths["raw_test"], engine="pyarrow")

    # Align tx_id from metadata so edges link deterministically to stable transaction IDs
    raw_train = raw_train.copy()
    raw_val = raw_val.copy()
    raw_test = raw_test.copy()
    raw_train["tx_id"] = m3_splits.meta_train["tx_id"].to_numpy()
    raw_val["tx_id"] = m3_splits.meta_val["tx_id"].to_numpy()
    raw_test["tx_id"] = m3_splits.meta_test["tx_id"].to_numpy()

    tracemalloc.start()
    t_total0 = time.perf_counter()

    # 2. Build temporal MultiDiGraph & extract causal Feature Set E incrementally
    t_gf0 = time.perf_counter()
    extractor = GraphFeatureExtractor(
        snapshot_interval_steps=int(temp_cfg["snapshot_interval_steps"]),
        hub_neighbor_cap=int(temp_cfg["hub_neighbor_cap"]),
        random_seed=seed,
    )
    store = NetworkXGraphStore(max_window_hours=int(max(temp_cfg["windows_hours"])))
    G_train, store, tr_stats = extractor.transform_dataframe_chronologically(raw_train, store=store)
    G_val, store, va_stats = extractor.transform_dataframe_chronologically(raw_val, store=store)
    G_test, store, te_stats = extractor.transform_dataframe_chronologically(raw_test, store=store)
    gf_elapsed = round(time.perf_counter() - t_gf0, 3)

    # Final post-test snapshot for historical graph investigation explorer
    final_snapshot = store.compute_snapshot(
        at_step=store.latest_committed_step,
        random_seed=seed,
    )

    # Fit scaler strictly on training graph features; preserve unscaled copies for trees
    g_scaler = StandardScaler()
    G_train_scaled = pd.DataFrame(
        g_scaler.fit_transform(G_train.to_numpy(dtype=np.float64)),
        columns=list(GRAPH_FEATURE_NAMES),
        index=G_train.index,
    ).astype(np.float32)
    G_val_scaled = pd.DataFrame(
        g_scaler.transform(G_val.to_numpy(dtype=np.float64)),
        columns=list(GRAPH_FEATURE_NAMES),
        index=G_val.index,
    ).astype(np.float32)
    G_test_scaled = pd.DataFrame(
        g_scaler.transform(G_test.to_numpy(dtype=np.float64)),
        columns=list(GRAPH_FEATURE_NAMES),
        index=G_test.index,
    ).astype(np.float32)

    X_tr_unscaled_m3 = (
        m3_splits.unscaled_X_train if m3_splits.unscaled_X_train is not None else m3_splits.X_train
    )
    X_va_unscaled_m3 = (
        m3_splits.unscaled_X_val if m3_splits.unscaled_X_val is not None else m3_splits.X_val
    )
    X_te_unscaled_m3 = (
        m3_splits.unscaled_X_test if m3_splits.unscaled_X_test is not None else m3_splits.X_test
    )

    # Assemble Feature Set E (unscaled + scaled) and enforce forbidden column absence
    E_train_unscaled = pd.concat([X_tr_unscaled_m3, G_train], axis=1)
    E_val_unscaled = pd.concat([X_va_unscaled_m3, G_val], axis=1)
    E_test_unscaled = pd.concat([X_te_unscaled_m3, G_test], axis=1)

    E_train_scaled = pd.concat([m3_splits.X_train, G_train_scaled], axis=1)
    E_val_scaled = pd.concat([m3_splits.X_val, G_val_scaled], axis=1)
    E_test_scaled = pd.concat([m3_splits.X_test, G_test_scaled], axis=1)

    for split_name, df_chk in (
        ("E_train", E_train_unscaled),
        ("E_val", E_val_unscaled),
        ("E_test", E_test_unscaled),
    ):
        if FORBIDDEN_INPUT_COLUMNS.intersection(df_chk.columns):
            raise ValueError(f"Leakage detected in {split_name}")

    E_train_unscaled.to_parquet(g_feat_dir / "train_unscaled.parquet", index=False)
    E_val_unscaled.to_parquet(g_feat_dir / "validation_unscaled.parquet", index=False)
    E_test_unscaled.to_parquet(g_feat_dir / "test_unscaled.parquet", index=False)
    E_train_scaled.to_parquet(g_feat_dir / "train_scaled.parquet", index=False)
    E_val_scaled.to_parquet(g_feat_dir / "validation_scaled.parquet", index=False)
    E_test_scaled.to_parquet(g_feat_dir / "test_scaled.parquet", index=False)
    joblib.dump(g_scaler, graph_dir / "graph_feature_scaler.joblib")

    graph_reg_entries = build_graph_feature_registry()
    (g_feat_dir / "graph_feature_registry.json").write_text(
        json.dumps(
            {
                "version": "v1_graph",
                "base_feature_count": int(len(X_tr_unscaled_m3.columns)),
                "new_graph_feature_count": len(GRAPH_FEATURE_NAMES),
                "total_feature_set_e_count": int(len(E_train_unscaled.columns)),
                "features": graph_reg_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. Suspicious pattern & fraud ring candidate discovery on PaySim graph
    t_pat0 = time.perf_counter()
    patterns = detect_suspicious_patterns(store, cfg=pat_cfg, random_seed=seed)
    rings = discover_fraud_ring_candidates(store, patterns, random_seed=seed)
    pat_elapsed = round(time.perf_counter() - t_pat0, 3)

    # 4. Controlled Synthetic Graph Pattern Suite (strictly separate from PaySim)
    synth_report = run_synthetic_graph_pattern_suite(pattern_cfg=pat_cfg, random_seed=seed)

    # 5. Controlled Graph-Enhanced ML Experiments (A..D) using identical model family & splits
    t_ml0 = time.perf_counter()
    base_model_key = str(ml_cfg["model_key"])
    cost_fp = float(ml_cfg["cost_fp"])
    cost_fn = float(ml_cfg["cost_fn"])

    cols_A = get_group_columns(m3_splits.feature_registry, "A_transaction_baseline")
    cols_C = get_group_columns(m3_splits.feature_registry, "D_relationship_enhanced")
    # Experiment B: transaction + temporal + behavioral (exclude the 8 M3 relationship cols)
    m3_rel_cols = {
        "previous_pair_transaction_count",
        "previous_pair_total_amount",
        "previous_pair_mean_amount",
        "time_since_previous_pair_transaction",
        "first_time_relationship_indicator",
        "previous_reverse_direction_transaction_count",
        "origin_counterparty_diversity",
        "destination_sender_diversity",
    }
    cols_B = [c for c in cols_C if c not in m3_rel_cols]
    cols_D = list(E_train_unscaled.columns)

    experiments = [
        (
            "Exp A: Transaction Baseline",
            cols_A,
            X_tr_unscaled_m3,
            X_va_unscaled_m3,
            X_te_unscaled_m3,
        ),
        ("Exp B: Tx + Behavioral", cols_B, X_tr_unscaled_m3, X_va_unscaled_m3, X_te_unscaled_m3),
        ("Exp C: + M3 Relationships", cols_C, X_tr_unscaled_m3, X_va_unscaled_m3, X_te_unscaled_m3),
        (
            "Exp D: + M6 Graph Features (Set E)",
            cols_D,
            E_train_unscaled,
            E_val_unscaled,
            E_test_unscaled,
        ),
    ]

    ablation_rows: list[dict[str, Any]] = []
    trained_map: dict[str, Any] = {}
    for exp_label, cols, Xtr_src, Xva_src, Xte_src in experiments:
        out = train_candidate_model(
            model_key=base_model_key,
            X_train=Xtr_src[cols],
            y_train=m3_splits.y_train,
            use_class_weight=False,
            random_seed=seed,
            n_jobs=int(ml_cfg["n_jobs"]),
            cv_splits=int(ml_cfg["cv_splits"]),
            hpo_n_iter=int(ml_cfg["hpo_n_iter"]),
        )
        va_probs = np.clip(
            out.estimator.predict_proba(Xva_src[cols].to_numpy(dtype=np.float32))[:, 1], 0.0, 1.0
        )
        th_info = optimize_decision_threshold(
            m3_splits.y_val, va_probs, cost_fp=cost_fp, cost_fn=cost_fn
        )
        tau = float(th_info["selected_threshold"])
        val_m = compute_classification_metrics(
            m3_splits.y_val, va_probs, threshold=tau, cost_fp=cost_fp, cost_fn=cost_fn
        )

        # Single held-out test evaluation per frozen experiment artifact
        te_probs = np.clip(
            out.estimator.predict_proba(Xte_src[cols].to_numpy(dtype=np.float32))[:, 1], 0.0, 1.0
        )
        t_inf0 = time.perf_counter()
        _ = out.estimator.predict_proba(
            Xte_src[cols].iloc[: min(200, len(Xte_src))].to_numpy(dtype=np.float32)
        )
        inf_ms = round((time.perf_counter() - t_inf0) * 1000.0 / max(min(200, len(Xte_src)), 1), 4)
        test_m = compute_classification_metrics(
            m3_splits.y_test, te_probs, threshold=tau, cost_fp=cost_fp, cost_fn=cost_fn
        )

        exp_slug = exp_label.split(":")[0].lower().replace(" ", "_") + "_v1"
        save_model_artifact(
            model_id=exp_slug,
            estimator=out.estimator,
            models_dir=g_models_dir,
            metadata={
                "experiment_label": exp_label,
                "model_key": base_model_key,
                "feature_count": len(cols),
                "feature_names_ordered": cols,
                "selected_threshold": tau,
                "validation_metrics": val_m,
                "test_metrics": test_m,
            },
        )
        ablation_rows.append(
            {
                "experiment": exp_label,
                "model_id": exp_slug,
                "model_key": base_model_key,
                "feature_count": len(cols),
                "training_duration_seconds": out.training_duration_seconds,
                "avg_inference_ms_per_tx": inf_ms,
                "selected_threshold": tau,
                "validation_metrics": val_m,
                "test_metrics": test_m,
            }
        )
        trained_map[exp_label] = (val_m, test_m)
        print(
            f"[Module 6] {exp_label} ({len(cols)} cols): Val PR-AUC={val_m['pr_auc']:.4f}, "
            f"Test PR-AUC={test_m['pr_auc']:.4f}",
            flush=True,
        )

    ml_elapsed = round(time.perf_counter() - t_ml0, 3)

    # Compare Exp C (without graph) vs Exp D (with graph)
    exp_c = ablation_rows[2]
    exp_d = ablation_rows[3]
    val_pr_delta = round(
        exp_d["validation_metrics"]["pr_auc"] - exp_c["validation_metrics"]["pr_auc"], 6
    )
    test_pr_delta = round(exp_d["test_metrics"]["pr_auc"] - exp_c["test_metrics"]["pr_auc"], 6)
    extra_tp = int(
        exp_d["test_metrics"]["confusion_matrix"]["tp"]
        - exp_c["test_metrics"]["confusion_matrix"]["tp"]
    )
    ml_verdict = (
        f"Graph features (Exp D) changed Validation PR-AUC by {val_pr_delta:+.6f} "
        f"and Held-Out Test PR-AUC by {test_pr_delta:+.6f} (Test TP delta: {extra_tp:+d}) "
        f"compared to non-graph relationships (Exp C)."
    )

    # Build lightweight tx_lookup index for /evidence/{tx_id} and benchmark sample investigation
    tx_lookup: dict[str, dict[str, Any]] = {}
    for df_raw in (raw_train, raw_val, raw_test):
        tids = df_raw["tx_id"].to_numpy()
        steps = df_raw["step"].to_numpy()
        types = df_raw["type"].astype(str).to_numpy()
        amts = df_raw["amount"].to_numpy()
        origs = df_raw["nameOrig"].astype(str).to_numpy()
        dests = df_raw["nameDest"].astype(str).to_numpy()
        for i in range(len(df_raw)):
            tid = str(tids[i])
            tx_lookup[tid] = {
                "tx_id": tid,
                "step": int(steps[i]),
                "type": str(types[i]),
                "amount": float(amts[i]),
                "nameOrig": str(origs[i]),
                "nameDest": str(dests[i]),
            }

    sample_acc = (
        rings[0].accounts[0]
        if rings and rings[0].accounts
        else (patterns[0].involved_accounts[0] if patterns else str(raw_train.iloc[0]["nameOrig"]))
    )
    sample_inv = investigate_account_neighborhood(
        account_id=sample_acc,
        store=store,
        snapshot=final_snapshot,
        patterns=patterns,
        hops=2,
    )
    sample_inv_ms = float(sample_inv["query_duration_ms"])

    total_elapsed = round(time.perf_counter() - t_total0, 3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Save persistent graph snapshot index (used read-only by FastAPI without rebuilding!)
    index_path = graph_dir / "graph_snapshot_index.joblib"
    joblib.dump(
        {
            "store": store,
            "snapshot": final_snapshot,
            "patterns": patterns,
            "rings": rings,
            "tx_lookup": tx_lookup,
            "extractor": extractor,
        },
        index_path,
        compress=3,
    )
    index_sha = hashlib.sha256(index_path.read_bytes()).hexdigest()
    index_mb = round(index_path.stat().st_size / (1024 * 1024), 2)

    benchmarks_payload = {
        "profile": cfg["profile"],
        "graph_feature_build_seconds": gf_elapsed,
        "pattern_detection_seconds": pat_elapsed,
        "ml_experiments_seconds": ml_elapsed,
        "total_pipeline_duration_seconds": total_elapsed,
        "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "sample_investigation_account": sample_acc,
        "sample_investigation_latency_ms": sample_inv_ms,
        "graph_index_size_mb": index_mb,
        "split_stats": {"train": tr_stats, "validation": va_stats, "test": te_stats},
        "measured_at_utc": datetime.now(UTC).isoformat(),
    }

    figs = _render_graph_visualizations(
        figures_dir=figures_dir,
        store=store,
        patterns=patterns,
        rings=rings,
        ablation_rows=ablation_rows,
        synth_report=synth_report,
        benchmarks=benchmarks_payload,
    )

    pat_counts_map: dict[str, int] = {}
    for p in patterns:
        pat_counts_map[p.pattern_type] = pat_counts_map.get(p.pattern_type, 0) + 1

    manifest_payload = {
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "profile": cfg["profile"],
        "dataset_version": m3_splits.feature_manifest["dataset_version"],
        "feature_version": "v1_graph",
        "graph_nodes": store.agg_digraph.number_of_nodes(),
        "graph_agg_edges": store.agg_digraph.number_of_edges(),
        "graph_multi_edges": store.total_committed_edges,
        "new_graph_features_count": len(GRAPH_FEATURE_NAMES),
        "total_feature_set_e_count": int(len(E_train_unscaled.columns)),
        "pattern_candidates_count": len(patterns),
        "pattern_counts_by_type": pat_counts_map,
        "fraud_ring_candidates_count": len(rings),
        "default_sample_account": sample_acc,
        "index_sha256": index_sha,
        "index_size_mb": index_mb,
        "limitations": [
            (
                "PaySim simulates mobile-money logs without real-world ground-truth "
                "fraud-ring labels."
            ),
            (
                "Structural multi-hop adjacency and communities do not prove end-to-end "
                "money laundering or criminal guilt."
            ),
            (
                "Heavy global graph metrics (PageRank, Louvain, WCC/SCC) run at "
                "step-interval snapshots rather than per single transaction."
            ),
            (
                "Graph Neural Networks (GraphSAGE/GAT) remain reserved future work "
                "(CPU lightweight profile)."
            ),
        ],
    }
    (graph_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2), encoding="utf-8"
    )
    (reports_dir / "patterns.json").write_text(
        json.dumps({"total": len(patterns), "items": [p.to_dict() for p in patterns]}, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "rings.json").write_text(
        json.dumps({"total": len(rings), "items": [r.to_dict() for r in rings]}, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "synthetic_pattern_tests.json").write_text(
        json.dumps(synth_report, indent=2), encoding="utf-8"
    )
    (reports_dir / "graph_model_comparison.json").write_text(
        json.dumps(
            {
                "base_model": base_model_key,
                "validation_pr_auc_delta_c_to_d": val_pr_delta,
                "test_pr_auc_delta_c_to_d": test_pr_delta,
                "extra_test_tp_detected": extra_tp,
                "verdict": ml_verdict,
                "experiments": ablation_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (reports_dir / "graph_benchmarks.json").write_text(
        json.dumps({**benchmarks_payload, "figures": figs}, indent=2),
        encoding="utf-8",
    )

    return {
        "manifest": manifest_payload,
        "patterns": [p.to_dict() for p in patterns],
        "rings": [r.to_dict() for r in rings],
        "synthetic_pattern_tests": synth_report,
        "model_comparison": ablation_rows,
        "verdict": ml_verdict,
        "benchmarks": benchmarks_payload,
        "sample_investigation": sample_inv,
    }
