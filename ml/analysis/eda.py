"""Comprehensive Exploratory Data Analysis and 15-chart visualization generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml.analysis.graph_exploration import run_graph_exploration  # noqa: E402
from ml.analysis.statistics import (  # noqa: E402
    compare_fraud_vs_genuine_distributions,
    compute_descriptive_statistics,
    compute_numeric_correlations,
)


def compute_eda_summary(
    df: pd.DataFrame,
    *,
    split_manifest: dict[str, Any] | None = None,
    dataset_label: str = "PaySim (Simulated)",
) -> dict[str, Any]:
    """Compute dataset overview, imbalance, type, amount, temporal, account, and balance EDA."""
    total_rows = int(len(df))
    fraud_count = int((df["isFraud"] == 1).sum())
    genuine_count = int((df["isFraud"] == 0).sum())
    fraud_rate = round(fraud_count / total_rows, 6) if total_rows > 0 else 0.0
    ratio_str = f"1:{round(genuine_count / fraud_count, 1)}" if fraud_count > 0 else "N/A"

    # A. Dataset overview
    overview = {
        "dataset_label": dataset_label,
        "total_transactions": total_rows,
        "total_columns": int(df.shape[1]),
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3),
        "unique_orig_accounts": int(df["nameOrig"].nunique()),
        "unique_dest_accounts": int(df["nameDest"].nunique()),
        "step_min": int(df["step"].min()) if total_rows > 0 else 0,
        "step_max": int(df["step"].max()) if total_rows > 0 else 0,
        "unique_steps": int(df["step"].nunique()),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "fraudulent_transactions": fraud_count,
        "genuine_transactions": genuine_count,
        "overall_fraud_rate": fraud_rate,
        "overall_fraud_pct": round(fraud_rate * 100.0, 4),
    }

    # B. Class imbalance
    class_imbalance = {
        "genuine_count": genuine_count,
        "fraud_count": fraud_count,
        "fraud_to_genuine_ratio": ratio_str,
        "fraud_prevalence_pct": round((fraud_count / total_rows) * 100.0, 4) if total_rows else 0.0,
        "genuine_pct": round((genuine_count / total_rows) * 100.0, 4) if total_rows else 0.0,
        "why_accuracy_is_misleading": (
            f"Predicting 'genuine' for every row achieves "
            f"{round((genuine_count / total_rows) * 100.0, 4) if total_rows else 0.0}% "
            "accuracy while catching 0% of fraudulent transactions."
        ),
    }

    # C. Transaction type analysis
    type_rows: list[dict[str, Any]] = []
    for tx_type, grp in df.groupby("type", observed=True):
        cnt = int(len(grp))
        f_cnt = int((grp["isFraud"] == 1).sum())
        tot_amt = float(grp["amount"].sum())
        f_amt = float(grp.loc[grp["isFraud"] == 1, "amount"].sum())
        type_rows.append(
            {
                "type": str(tx_type),
                "transaction_count": cnt,
                "share_of_transactions_pct": round((cnt / total_rows) * 100.0, 4)
                if total_rows
                else 0.0,
                "total_amount": round(tot_amt, 2),
                "average_amount": round(float(grp["amount"].mean()), 2),
                "median_amount": round(float(grp["amount"].median()), 2),
                "fraud_count": f_cnt,
                "within_type_fraud_rate_pct": round((f_cnt / cnt) * 100.0, 4) if cnt else 0.0,
                "share_of_all_fraud_pct": round((f_cnt / fraud_count) * 100.0, 4)
                if fraud_count
                else 0.0,
                "fraudulent_amount_sum": round(f_amt, 2),
            }
        )
    type_rows.sort(key=lambda r: r["transaction_count"], reverse=True)

    # D. Amount analysis
    amt = df["amount"].astype("float64")
    quantiles = {
        q_lbl: round(float(amt.quantile(q)), 2)
        for q_lbl, q in (
            ("p01", 0.01),
            ("p05", 0.05),
            ("p25", 0.25),
            ("p50", 0.50),
            ("p75", 0.75),
            ("p90", 0.90),
            ("p95", 0.95),
            ("p99", 0.99),
        )
    }
    p99 = quantiles["p99"]
    amount_analysis = {
        "min": round(float(amt.min()), 2),
        "max": round(float(amt.max()), 2),
        "mean": round(float(amt.mean()), 2),
        "median": round(float(amt.median()), 2),
        "std": round(float(amt.std(ddof=1)) if total_rows > 1 else 0.0, 2),
        "quantiles": quantiles,
        "high_value_above_p99_count": int((amt > p99).sum()),
        "fraud_amount_mean": round(float(df.loc[df["isFraud"] == 1, "amount"].mean()), 2)
        if fraud_count > 0
        else 0.0,
        "fraud_amount_median": round(float(df.loc[df["isFraud"] == 1, "amount"].median()), 2)
        if fraud_count > 0
        else 0.0,
        "genuine_amount_mean": round(float(df.loc[df["isFraud"] == 0, "amount"].mean()), 2)
        if genuine_count > 0
        else 0.0,
        "genuine_amount_median": round(float(df.loc[df["isFraud"] == 0, "amount"].median()), 2)
        if genuine_count > 0
        else 0.0,
    }

    # E. Temporal analysis (simulated hourly steps, never calendar dates)
    step_grp = df.groupby("step", sort=True)
    temporal_series: list[dict[str, Any]] = []
    for step_val, grp in step_grp:
        cnt = int(len(grp))
        f_cnt = int((grp["isFraud"] == 1).sum())
        temporal_series.append(
            {
                "step": int(step_val),
                "tx_count": cnt,
                "fraud_count": f_cnt,
                "fraud_rate_pct": round((f_cnt / cnt) * 100.0, 4) if cnt else 0.0,
                "total_amount": round(float(grp["amount"].sum()), 2),
            }
        )
    vol_arr = np.array([item["tx_count"] for item in temporal_series], dtype="float64")
    vol_threshold = float(vol_arr.mean() + 2 * vol_arr.std()) if len(vol_arr) > 1 else float("inf")
    spike_steps = [item["step"] for item in temporal_series if item["tx_count"] > vol_threshold]

    temporal_analysis = {
        "note": "Simulated hourly steps (`step`), not actual calendar timestamps.",
        "step_count": len(temporal_series),
        "peak_volume_step": max(temporal_series, key=lambda x: x["tx_count"])
        if temporal_series
        else None,
        "peak_fraud_step": max(temporal_series, key=lambda x: x["fraud_count"])
        if temporal_series
        else None,
        "unusual_volume_spike_steps": spike_steps[:25],
        "series": temporal_series,
    }

    # F. Account behavior analysis (retrospective EDA only)
    out_counts = df.groupby("nameOrig", observed=True).size()
    in_counts = df.groupby("nameDest", observed=True).size()
    orig_unique_dest = df.groupby("nameOrig", observed=True)["nameDest"].nunique()
    dest_unique_orig = df.groupby("nameDest", observed=True)["nameOrig"].nunique()
    pair_counts = df.groupby(["nameOrig", "nameDest"], observed=True).size()
    repeated_pairs = int((pair_counts > 1).sum())
    fraud_orig_accounts = int(df.loc[df["isFraud"] == 1, "nameOrig"].nunique())
    fraud_dest_accounts = int(df.loc[df["isFraud"] == 1, "nameDest"].nunique())

    account_behavior = {
        "retrospective_eda_only": True,
        "warning": (
            "Fraud-associated account counts are retrospective EDA only and "
            "must NOT be reused as future model features."
        ),
        "max_outgoing_per_account": int(out_counts.max()) if not out_counts.empty else 0,
        "mean_outgoing_per_account": round(float(out_counts.mean()), 3)
        if not out_counts.empty
        else 0.0,
        "max_incoming_per_account": int(in_counts.max()) if not in_counts.empty else 0,
        "mean_incoming_per_account": round(float(in_counts.mean()), 3)
        if not in_counts.empty
        else 0.0,
        "max_unique_dest_per_orig": int(orig_unique_dest.max())
        if not orig_unique_dest.empty
        else 0,
        "max_unique_orig_per_dest": int(dest_unique_orig.max())
        if not dest_unique_orig.empty
        else 0,
        "repeated_orig_dest_pairs": repeated_pairs,
        "top_originating_accounts": [
            {"account": str(acc), "tx_count": int(cnt)}
            for acc, cnt in out_counts.sort_values(ascending=False).head(5).items()
        ],
        "top_destination_accounts": [
            {"account": str(acc), "tx_count": int(cnt)}
            for acc, cnt in in_counts.sort_values(ascending=False).head(5).items()
        ],
        "retrospective_fraud_orig_accounts": fraud_orig_accounts,
        "retrospective_fraud_dest_accounts": fraud_dest_accounts,
    }

    # G. Balance analysis
    balance_analysis = {
        "pre_tx_orig_zero_count": int((df["oldbalanceOrg"] == 0).sum()),
        "pre_tx_dest_zero_count": int((df["oldbalanceDest"] == 0).sum()),
        "post_tx_orig_zero_count": int((df["newbalanceOrig"] == 0).sum()),
        "post_tx_dest_zero_count": int((df["newbalanceDest"] == 0).sum()),
        "merchant_dest_count": int(df["nameDest"].astype("string").str.startswith("M").sum()),
        "pre_auth_model_rule": (
            "newbalanceOrig and newbalanceDest are post-transaction outcomes and are EXCLUDED "
            "from future pre-authorization models."
        ),
    }

    # H. Statistical summaries & tests
    descriptive_stats = compute_descriptive_statistics(df)
    correlations = compute_numeric_correlations(df)
    dist_tests = compare_fraud_vs_genuine_distributions(df)

    return {
        "overview": overview,
        "class_imbalance": class_imbalance,
        "transaction_types": type_rows,
        "amount_analysis": amount_analysis,
        "temporal_analysis": temporal_analysis,
        "account_behavior": account_behavior,
        "balance_analysis": balance_analysis,
        "statistical_analysis": {
            "descriptive_statistics": descriptive_stats,
            "correlations": correlations,
            "distribution_tests": dist_tests,
        },
        "splits": split_manifest,
    }


def generate_eda_visualizations(
    df: pd.DataFrame,
    eda_summary: dict[str, Any],
    *,
    figures_dir: str | Path,
    dataset_tag: str = "PaySim (Simulated) | Training/Retained Partition",
) -> list[str]:
    """Generate visualizations 1–13 (14–15 handled by graph_exploration) from actual data."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    generated: list[str] = []

    def _save(fig: plt.Figure, filename: str) -> None:
        path = out_dir / filename
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        generated.append(str(path))

    # 1. Fraud vs genuine class distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = [
        eda_summary["class_imbalance"]["genuine_count"],
        eda_summary["class_imbalance"]["fraud_count"],
    ]
    bars = ax.bar(["Genuine (0)", "Fraud (1)"], counts, color=["#2563eb", "#dc2626"])
    for bar, val in zip(bars, counts, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val, f"{val:,}", ha="center", va="bottom", fontsize=9
        )
    ax.set_title(f"Fraud vs. Genuine Class Distribution\n{dataset_tag}")
    ax.set_ylabel("Transaction Count")
    _save(fig, "01_class_distribution.png")

    # 2. Logarithmic class distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(["Genuine (0)", "Fraud (1)"], [max(c, 1) for c in counts], color=["#2563eb", "#dc2626"])
    ax.set_yscale("log")
    ax.set_title(f"Logarithmic Class Distribution (Log10 Scale)\n{dataset_tag}")
    ax.set_ylabel("Transaction Count (log scale)")
    _save(fig, "02_class_distribution_log.png")

    # 3. Transaction type distribution
    types_data = eda_summary["transaction_types"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    t_names = [r["type"] for r in types_data]
    t_cnts = [r["transaction_count"] for r in types_data]
    ax.bar(t_names, t_cnts, color="#0284c7")
    ax.set_title(f"Transaction Type Distribution\n{dataset_tag}")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Transaction Count")
    _save(fig, "03_transaction_type_distribution.png")

    # 4. Fraud rate by transaction type
    fig, ax = plt.subplots(figsize=(8, 4.5))
    f_rates = [r["within_type_fraud_rate_pct"] for r in types_data]
    bars = ax.bar(t_names, f_rates, color="#dc2626")
    for bar, val in zip(bars, f_rates, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val,
            f"{val:.3f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_title(f"Within-Type Fraud Rate (%)\n{dataset_tag}")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Fraud Rate (%)")
    _save(fig, "04_fraud_rate_by_type.png")

    # 5. Transaction amount distribution (log1p)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    log_amt = np.log1p(np.maximum(df["amount"].to_numpy(dtype="float64"), 0.0))
    ax.hist(log_amt, bins=50, color="#0ea5e9", edgecolor="white", alpha=0.85)
    ax.set_title(f"Transaction Amount Distribution (log1p Currency Units)\n{dataset_tag}")
    ax.set_xlabel("log(1 + Amount)")
    ax.set_ylabel("Frequency (Transactions)")
    _save(fig, "05_transaction_amount_distribution.png")

    # 6. Fraud vs genuine amount comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    plot_df = pd.DataFrame(
        {
            "Class": np.where(df["isFraud"] == 1, "Fraud (1)", "Genuine (0)"),
            "log1p_amount": log_amt,
        }
    )
    sns.boxplot(
        data=plot_df,
        x="Class",
        y="log1p_amount",
        hue="Class",
        palette={"Genuine (0)": "#2563eb", "Fraud (1)": "#dc2626"},
        legend=False,
        ax=ax,
    )
    ax.set_title(f"Fraud vs. Genuine Amount Comparison (log1p)\n{dataset_tag}")
    ax.set_ylabel("log(1 + Amount)")
    _save(fig, "06_fraud_vs_genuine_amount.png")

    # 7. Transaction volume over time
    t_series = eda_summary["temporal_analysis"]["series"]
    steps = [p["step"] for p in t_series]
    vols = [p["tx_count"] for p in t_series]
    rates = [p["fraud_rate_pct"] for p in t_series]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(steps, vols, color="#2563eb", linewidth=1.6, label="Transactions / Step")
    ax.set_title(f"Transaction Volume Over Simulated Time Steps\n{dataset_tag}")
    ax.set_xlabel("Simulated Step (~1 Hour Units)")
    ax.set_ylabel("Transaction Volume")
    ax.legend()
    _save(fig, "07_volume_over_time.png")

    # 8. Fraud rate over time
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(steps, rates, color="#dc2626", linewidth=1.5, label="Fraud Rate (%)")
    ax.set_title(f"Fraud Rate Over Simulated Time Steps\n{dataset_tag}")
    ax.set_xlabel("Simulated Step (~1 Hour Units)")
    ax.set_ylabel("Fraud Rate (%)")
    ax.legend()
    _save(fig, "08_fraud_rate_over_time.png")

    # 9. Account transaction frequency distribution
    out_freq = df.groupby("nameOrig", observed=True).size().to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vals, cnts = np.unique(out_freq, return_counts=True)
    ax.bar(vals[:20].astype(str), cnts[:20], color="#4f46e5")
    ax.set_yscale("log")
    ax.set_title(f"Originating Account Transaction Frequency Distribution\n{dataset_tag}")
    ax.set_xlabel("Transactions Originated by Account")
    ax.set_ylabel("Account Count (log scale)")
    _save(fig, "09_account_frequency_distribution.png")

    # 10. Incoming and outgoing account activity
    in_freq = df.groupby("nameDest", observed=True).size().to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(
        [np.log1p(out_freq), np.log1p(in_freq)],
        bins=25,
        label=["Outgoing (nameOrig)", "Incoming (nameDest)"],
        color=["#0ea5e9", "#f59e0b"],
        alpha=0.75,
    )
    ax.set_yscale("log")
    ax.set_title(f"Incoming vs. Outgoing Account Activity Distribution\n{dataset_tag}")
    ax.set_xlabel("log(1 + Transaction Count per Account)")
    ax.set_ylabel("Account Count (log scale)")
    ax.legend()
    _save(fig, "10_incoming_outgoing_activity.png")

    # 11. Numeric feature correlation heatmap
    pearson_dict = eda_summary["statistical_analysis"]["correlations"]["pearson"]
    corr_df = pd.DataFrame(pearson_dict)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title(f"Numeric Feature Pearson Correlation Heatmap\n{dataset_tag}")
    _save(fig, "11_numeric_correlation_heatmap.png")

    # 12. Balance distribution comparison (pre-tx vs post-tx)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bal_sample = df[["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]].copy()
    for col in bal_sample.columns:
        bal_sample[col] = np.log1p(np.maximum(bal_sample[col].to_numpy(dtype="float64"), 0.0))
    melted = bal_sample.melt(var_name="BalanceField", value_name="log1p_balance")
    sns.boxplot(data=melted, x="BalanceField", y="log1p_balance", color="#0284c7", ax=ax)
    ax.set_title(f"Pre-Tx vs. Post-Tx Balance Distributions (log1p)\n{dataset_tag}")
    ax.set_ylabel("log(1 + Balance)")
    _save(fig, "12_balance_distribution_comparison.png")

    # 13. Chronological dataset split visualization
    fig, ax = plt.subplots(figsize=(8, 4.5))
    split_manifest = eda_summary.get("splits")
    if split_manifest and "partitions" in split_manifest:
        parts = split_manifest["partitions"]
        p_names = ["train", "val", "test"]
        p_rows = [parts[p]["row_count"] for p in p_names]
        p_frauds = [parts[p]["fraud_count"] for p in p_names]
        labels = [
            f"{p.upper()}\n(steps {parts[p]['step_min']}..{parts[p]['step_max']})" for p in p_names
        ]
        bars = ax.bar(labels, p_rows, color=["#2563eb", "#0ea5e9", "#6366f1"])
        for bar, r_cnt, f_cnt in zip(bars, p_rows, p_frauds, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                r_cnt,
                f"{r_cnt:,} rows\n({f_cnt:,} fraud)",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    else:
        ax.text(0.5, 0.5, "Split manifest unavailable", ha="center", va="center")
    ax.set_title(f"Chronological Train / Validation / Test Splits\n{dataset_tag}")
    ax.set_ylabel("Transaction Count")
    _save(fig, "13_chronological_splits.png")

    return generated


def run_full_eda(
    df: pd.DataFrame,
    *,
    eda_dir: str | Path,
    figures_dir: str | Path,
    split_manifest: dict[str, Any] | None = None,
    graph_max_edges: int = 25_000,
    graph_max_steps: int | None = 24,
    dataset_label: str = "PaySim (Simulated)",
) -> dict[str, Any]:
    """Run statistical EDA, 15 visualizations, and lightweight graph exploration."""
    summary = compute_eda_summary(df, split_manifest=split_manifest, dataset_label=dataset_label)
    figs_1_13 = generate_eda_visualizations(
        df, summary, figures_dir=figures_dir, dataset_tag=dataset_label
    )
    graph_summary = run_graph_exploration(
        df,
        eda_dir=eda_dir,
        figures_dir=figures_dir,
        max_edges=graph_max_edges,
        max_steps=graph_max_steps,
        dataset_tag=dataset_label,
    )
    summary["graph_exploration"] = graph_summary
    summary["visualizations"] = figs_1_13 + list(graph_summary.get("visualizations", []))

    out_dir = Path(eda_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
