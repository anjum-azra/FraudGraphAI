"""Unified causal feature engineering pipeline for offline batch and sequential replay."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml.data.schema import PAYSIM_TRANSACTION_TYPES  # noqa: E402
from ml.features.account_features import extract_account_features  # noqa: E402
from ml.features.amount_features import extract_amount_features  # noqa: E402
from ml.features.base_features import extract_base_features  # noqa: E402
from ml.features.behavioral_features import extract_behavioral_features  # noqa: E402
from ml.features.feature_registry import (  # noqa: E402
    build_feature_registry,
    resolve_feature_groups,
    save_registry_json,
)
from ml.features.historical_state import HistoricalState  # noqa: E402
from ml.features.preprocessing import FeaturePreprocessor  # noqa: E402
from ml.features.relationship_features import extract_relationship_features  # noqa: E402
from ml.features.rolling_features import extract_rolling_features  # noqa: E402
from ml.features.temporal_features import extract_temporal_features  # noqa: E402

logger = logging.getLogger(__name__)


def load_feature_config(config_path: str | Path = "configs/features.yaml") -> dict[str, Any]:
    """Load Module 3 YAML feature engineering configuration."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid feature config in {path}")
    return data


def compute_transaction_feature_dict(
    *,
    step: int,
    tx_type: str,
    amount: float,
    orig_id: str,
    dest_id: str,
    oldbalance_orig: float,
    oldbalance_dest: float,
    state: HistoricalState,
    windows: tuple[int, ...] = (1, 6, 24, 72),
    min_history_for_zscore: int = 3,
) -> dict[str, float]:
    """Compute the complete causal feature dictionary for a single transaction from `state`."""
    orig_hist = state.get_account(orig_id)
    dest_hist = state.get_account(dest_id)
    pair_hist = state.get_pair(orig_id, dest_id)
    rev_pair_hist = state.get_pair(dest_id, orig_id)

    base = extract_base_features(
        amount=amount,
        oldbalance_orig=oldbalance_orig,
        oldbalance_dest=oldbalance_dest,
        orig_id=orig_id,
        dest_id=dest_id,
    )
    amt_feats = extract_amount_features(
        amount=amount,
        tx_type=tx_type,
        oldbalance_orig=oldbalance_orig,
        oldbalance_dest=oldbalance_dest,
    )
    ohe_feats = {f"type_{t}": 1.0 if str(tx_type) == t else 0.0 for t in PAYSIM_TRANSACTION_TYPES}
    temp_feats = extract_temporal_features(step=step, min_train_step=state.min_train_step)
    acct_feats = extract_account_features(
        step=step,
        tx_type=tx_type,
        amount=amount,
        orig_hist=orig_hist,
        dest_hist=dest_hist,
    )
    roll_feats = extract_rolling_features(
        step=step, orig_hist=orig_hist, dest_hist=dest_hist, windows=windows
    )
    vel_feats = extract_velocity_features(rolling_feats=roll_feats, account_feats=acct_feats)
    behav_feats = extract_behavioral_features(
        tx_type=tx_type,
        amount=amount,
        orig_id=orig_id,
        dest_id=dest_id,
        orig_hist=orig_hist,
        dest_hist=dest_hist,
        rolling_feats=roll_feats,
        min_history_for_zscore=min_history_for_zscore,
    )
    rel_feats = extract_relationship_features(
        step=step,
        pair_hist=pair_hist,
        reverse_pair_hist=rev_pair_hist,
        orig_hist=orig_hist,
        dest_hist=dest_hist,
    )

    return {
        **base,
        **amt_feats,
        **ohe_feats,
        **temp_feats,
        **acct_feats,
        **roll_feats,
        **vel_feats,
        **behav_feats,
        **rel_feats,
    }


class FeatureEngineeringPipeline:
    """Shared offline/online causal feature pipeline guaranteeing zero training-serving skew."""

    def __init__(
        self,
        *,
        windows: tuple[int, ...] = (1, 6, 24, 72),
        min_history_for_zscore: int = 3,
        scale_numeric: bool = True,
        min_train_step: int = 1,
    ) -> None:
        self.windows = windows
        self.min_history_for_zscore = min_history_for_zscore
        self.scale_numeric = scale_numeric
        self.min_train_step = min_train_step
        self.registry = build_feature_registry(windows=windows)
        self.ordered_feature_names = [d.name for d in self.registry]
        self.preprocessor: FeaturePreprocessor | None = None

    def create_state(self) -> HistoricalState:
        """Initialize a fresh causal HistoricalState."""
        return HistoricalState(
            max_window_hours=max(self.windows),
            min_train_step=self.min_train_step,
        )

    def transform_step_batch(
        self,
        step_df: pd.DataFrame,
        state: HistoricalState,
        *,
        update_state: bool = True,
    ) -> pd.DataFrame:
        """Score ALL rows in a single time step against frozen prior state, then update state."""
        rows_out: list[dict[str, float]] = []
        # Use itertuples strictly on eligible pre-tx columns only (never passes labels/newbalances!)
        steps = step_df["step"].to_numpy()
        types = step_df["type"].astype("string").to_numpy()
        amounts = step_df["amount"].to_numpy(dtype=float)
        origs = step_df["nameOrig"].astype("string").to_numpy()
        dests = step_df["nameDest"].astype("string").to_numpy()
        old_origs = step_df["oldbalanceOrg"].to_numpy(dtype=float)
        old_dests = step_df["oldbalanceDest"].to_numpy(dtype=float)

        n = len(step_df)
        for i in range(n):
            feat_dict = compute_transaction_feature_dict(
                step=int(steps[i]),
                tx_type=str(types[i]),
                amount=float(amounts[i]),
                orig_id=str(origs[i]),
                dest_id=str(dests[i]),
                oldbalance_orig=float(old_origs[i]),
                oldbalance_dest=float(old_dests[i]),
                state=state,
                windows=self.windows,
                min_history_for_zscore=self.min_history_for_zscore,
            )
            rows_out.append(feat_dict)

        if update_state:
            for i in range(n):
                state.commit_transaction(
                    step=int(steps[i]),
                    tx_type=str(types[i]),
                    amount=float(amounts[i]),
                    orig=str(origs[i]),
                    dest=str(dests[i]),
                )

        return pd.DataFrame(rows_out, columns=self.ordered_feature_names, index=step_df.index)

    def transform_dataframe_chronologically(
        self,
        df: pd.DataFrame,
        *,
        state: HistoricalState | None = None,
    ) -> tuple[pd.DataFrame, HistoricalState]:
        """Process an entire partition step-by-step chronologically, returning raw features."""
        active_state = state if state is not None else self.create_state()
        if df.empty:
            return pd.DataFrame(columns=self.ordered_feature_names), active_state

        chunks: list[pd.DataFrame] = []
        # Group by sorted `step` so every transaction in step `t` sees identical history `< t`
        for _, step_df in df.groupby("step", sort=True):
            step_feats = self.transform_step_batch(step_df, active_state, update_state=True)
            chunks.append(step_feats)

        out = pd.concat(chunks, axis=0).reindex(df.index)
        return out[self.ordered_feature_names], active_state

    def transform_single_transaction(
        self,
        tx: dict[str, Any],
        state: HistoricalState,
        *,
        apply_preprocessor: bool = False,
        apply_scaling: bool | None = None,
        commit_state: bool = False,
    ) -> dict[str, float]:
        """Compute causal feature vector for a single transaction (online replay parity)."""
        raw_dict = compute_transaction_feature_dict(
            step=int(tx["step"]),
            tx_type=str(tx["type"]),
            amount=float(tx["amount"]),
            orig_id=str(tx["nameOrig"]),
            dest_id=str(tx["nameDest"]),
            oldbalance_orig=float(tx["oldbalanceOrg"]),
            oldbalance_dest=float(tx["oldbalanceDest"]),
            state=state,
            windows=self.windows,
            min_history_for_zscore=self.min_history_for_zscore,
        )
        if apply_preprocessor:
            if self.preprocessor is None:
                raise RuntimeError("Preprocessor not fitted/loaded.")
            df_one = pd.DataFrame([raw_dict], columns=self.ordered_feature_names)
            t_series = pd.Series([str(tx["type"])])
            transformed = self.preprocessor.transform(df_one, t_series, apply_scaling=apply_scaling)
            result = {col: float(transformed.iloc[0][col]) for col in transformed.columns}
        else:
            result = {col: float(raw_dict[col]) for col in self.ordered_feature_names}

        if commit_state:
            state.commit_transaction(
                step=int(tx["step"]),
                tx_type=str(tx["type"]),
                amount=float(tx["amount"]),
                orig=str(tx["nameOrig"]),
                dest=str(tx["nameDest"]),
            )
        return result


from ml.features.velocity_features import extract_velocity_features  # noqa: E402


def compute_feature_quality_report(
    train_raw_features: pd.DataFrame,
    train_target: pd.Series,
    *,
    registry_groups: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Analyze training feature distributions, sparsity, constants, duplicates, and correlations."""
    n_rows = int(len(train_raw_features))
    cols = list(train_raw_features.columns)

    missing_pct = {
        c: round(float(train_raw_features[c].isna().mean() * 100.0), 4)
        for c in cols
        if train_raw_features[c].isna().any()
    }
    inf_counts = {
        c: int(np.isinf(train_raw_features[c].to_numpy(dtype=np.float64)).sum())
        for c in cols
        if np.isinf(train_raw_features[c].to_numpy(dtype=np.float64)).any()
    }

    stds = train_raw_features.std(ddof=0)
    constant_features = [c for c in cols if float(stds.get(c, 0.0)) == 0.0]

    near_constant: list[str] = []
    sparsity_zero_pct: dict[str, float] = {}
    for c in cols:
        series = train_raw_features[c]
        zero_share = float((series == 0).mean() * 100.0)
        sparsity_zero_pct[c] = round(zero_share, 2)
        top_freq = (
            float(series.value_counts(normalize=True, dropna=False).iloc[0]) if n_rows > 0 else 1.0
        )
        if c not in constant_features and top_freq >= 0.999:
            near_constant.append(c)

    # Duplicate columns check on non-constant columns
    non_const = [c for c in cols if c not in constant_features]
    duplicate_pairs: list[list[str]] = []
    seen_hashes: dict[str, str] = {}
    for c in non_const:
        arr = train_raw_features[c].to_numpy(dtype=np.float64)
        h = hashlib.md5(arr.tobytes()).hexdigest()
        if h in seen_hashes:
            duplicate_pairs.append([seen_hashes[h], c])
        else:
            seen_hashes[h] = c

    # Highly correlated pairs (|r| >= 0.95) on non-constant features
    corr_mat = train_raw_features[non_const].corr(method="pearson").abs()
    high_corr_pairs: list[dict[str, Any]] = []
    for i, c1 in enumerate(non_const):
        for c2 in non_const[i + 1 :]:
            val = float(corr_mat.loc[c1, c2])
            if np.isfinite(val) and val >= 0.95:
                high_corr_pairs.append(
                    {"feature_a": c1, "feature_b": c2, "abs_pearson_r": round(val, 4)}
                )

    # Cold-start prevalence
    orig_cs = (
        round(float(train_raw_features["origin_cold_start_flag"].mean() * 100.0), 4)
        if "origin_cold_start_flag" in train_raw_features.columns
        else 0.0
    )
    dest_cs = (
        round(float(train_raw_features["destination_cold_start_flag"].mean() * 100.0), 4)
        if "destination_cold_start_flag" in train_raw_features.columns
        else 0.0
    )

    # Training-only exploratory Spearman associations (never used for selection without model eval)
    target_assoc: list[dict[str, Any]] = []
    y = train_target.to_numpy(dtype=np.float64)
    if np.std(y) > 0:
        for c in non_const:
            rho = float(train_raw_features[c].corr(train_target.astype(float), method="spearman"))
            if np.isfinite(rho):
                target_assoc.append({"feature": c, "spearman_rho": round(rho, 4)})
    target_assoc.sort(key=lambda item: abs(item["spearman_rho"]), reverse=True)

    summary_stats = {
        c: {
            "min": round(float(train_raw_features[c].min()), 4),
            "median": round(float(train_raw_features[c].median()), 4),
            "mean": round(float(train_raw_features[c].mean()), 4),
            "std": round(float(train_raw_features[c].std(ddof=1)) if n_rows > 1 else 0.0, 4),
            "max": round(float(train_raw_features[c].max()), 4),
        }
        for c in cols[:25]
    }

    return {
        "partition": "train",
        "row_count": n_rows,
        "feature_count": len(cols),
        "missing_value_pct": missing_pct,
        "infinite_value_counts": inf_counts,
        "constant_features": constant_features,
        "near_constant_features": near_constant,
        "duplicate_feature_pairs": duplicate_pairs,
        "high_correlation_pairs": high_corr_pairs[:50],
        "cold_start_stats": {
            "origin_cold_start_pct": orig_cs,
            "destination_cold_start_pct": dest_cs,
        },
        "group_dimensionality": {k: int(v["feature_count"]) for k, v in registry_groups.items()},
        "top_training_spearman_associations": target_assoc[:15],
        "sample_numeric_distributions": summary_stats,
        "zero_sparsity_pct_top15": dict(
            sorted(sparsity_zero_pct.items(), key=lambda kv: kv[1], reverse=True)[:15]
        ),
        "note": (
            "Constant or correlated features are documented here without blind deletion; "
            "tree models vs linear models handle collinearity differently in Module 4."
        ),
    }


def render_feature_visualizations(
    train_raw: pd.DataFrame,
    train_target: pd.Series,
    quality_report: dict[str, Any],
    *,
    figures_dir: str | Path,
    dataset_tag: str = "PaySim (lightweight) | Train Partition",
) -> list[str]:
    """Generate Module 3 training-data feature analysis charts from actual values."""
    out = Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    def _save(fig: plt.Figure, filename: str) -> None:
        p = out / filename
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # 1. Raw vs log-transformed amount
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(train_raw["transaction_amount"], bins=40, color="#2563eb", alpha=0.85)
    axes[0].set_title(f"Raw Amount\n{dataset_tag}")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Count")
    axes[1].hist(train_raw["log_transaction_amount"], bins=40, color="#0ea5e9", alpha=0.85)
    axes[1].set_title(f"Log-Transformed Amount\n{dataset_tag}")
    axes[1].set_xlabel("ln(1 + Amount)")
    _save(fig, "01_raw_vs_log_amount.png")

    # 2. Cold-start account distribution
    fig, ax = plt.subplots(figsize=(7, 4.2))
    cs = quality_report["cold_start_stats"]
    ax.bar(
        ["Origin Cold Start (%)", "Destination Cold Start (%)"],
        [cs["origin_cold_start_pct"], cs["destination_cold_start_pct"]],
        color=["#f59e0b", "#38bdf8"],
    )
    ax.set_ylim(0, 105)
    ax.set_title(f"Cold-Start Account Prevalence\n{dataset_tag}")
    ax.set_ylabel("Percentage (%)")
    _save(fig, "02_cold_start_prevalence.png")

    # 3. Rolling-window & destination historical activity
    fig, ax = plt.subplots(figsize=(8, 4.2))
    dest_cols = [
        "destination_tx_count_last_1h",
        "destination_tx_count_last_6h",
        "destination_tx_count_last_24h",
        "destination_tx_count_last_72h",
    ]
    means = [float(train_raw[c].mean()) for c in dest_cols]
    ax.bar(["1h", "6h", "24h", "72h"], means, color="#4f46e5")
    ax.set_title(f"Mean Destination Rolling-Window Activity\n{dataset_tag}")
    ax.set_xlabel("Rolling Lookback Window (Simulated Hours)")
    ax.set_ylabel("Mean Transaction Count")
    _save(fig, "03_rolling_window_activity.png")

    # 4. Behavioral deviation & velocity distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(
        train_raw["destination_short_to_long_activity_ratio"].clip(0, 20),
        bins=35,
        color="#0284c7",
    )
    axes[0].set_title(f"Destination Velocity Ratio (1h vs 24h)\n{dataset_tag}")
    axes[0].set_xlabel("Velocity Ratio (clipped 0..20)")
    axes[1].hist(
        train_raw["destination_transaction_amount_zscore"].clip(-5, 10),
        bins=35,
        color="#7c3aed",
    )
    axes[1].set_title(f"Destination Amount Z-Score\n{dataset_tag}")
    axes[1].set_xlabel("Z-Score (clipped -5..10)")
    _save(fig, "04_velocity_and_deviation.png")

    # 5. Feature group dimensionality
    fig, ax = plt.subplots(figsize=(8, 4.2))
    grp_dim = quality_report["group_dimensionality"]
    ax.barh(list(grp_dim.keys()), list(grp_dim.values()), color="#2563eb")
    ax.set_title(f"Feature Group Dimensionality\n{dataset_tag}")
    ax.set_xlabel("Feature Count")
    _save(fig, "05_feature_group_dimensionality.png")

    # 6. Correlation heatmap of core numeric features
    subset_cols = [
        c
        for c in (
            "log_transaction_amount",
            "origin_balance_before",
            "destination_balance_before",
            "amount_to_origin_balance_ratio",
            "destination_previous_incoming_count",
            "destination_tx_count_last_24h",
            "destination_short_to_long_activity_ratio",
            "destination_transaction_amount_zscore",
            "first_time_relationship_indicator",
        )
        if c in train_raw.columns
    ]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        train_raw[subset_cols].corr().fillna(0.0),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax,
    )
    ax.set_title(f"Engineered Feature Correlation Heatmap\n{dataset_tag}")
    _save(fig, "06_feature_correlation_heatmap.png")

    # 7. Selected fraud vs genuine feature distributions (Train partition only)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    comp_df = pd.DataFrame(
        {
            "Class": np.where(train_target == 1, "Fraud", "Genuine"),
            "log_amount": train_raw["log_transaction_amount"],
            "bal_ratio": np.log1p(train_raw["amount_to_origin_balance_ratio"]),
        }
    )
    sns.boxplot(
        data=comp_df,
        x="Class",
        y="log_amount",
        hue="Class",
        palette={"Genuine": "#2563eb", "Fraud": "#dc2626"},
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title(f"log(1+Amount) by Class\n{dataset_tag}")
    sns.boxplot(
        data=comp_df,
        x="Class",
        y="bal_ratio",
        hue="Class",
        palette={"Genuine": "#2563eb", "Fraud": "#dc2626"},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title(f"log(1+Amount/OrigBal) by Class\n{dataset_tag}")
    _save(fig, "07_fraud_vs_genuine_features.png")

    return saved


def execute_feature_engineering_pipeline(
    *,
    config_path: str | Path = "configs/features.yaml",
    profile_label: str = "lightweight",
    root_dir: str | Path = ".",
) -> dict[str, Any]:
    """Run full Module 3 chronological feature pipeline from Module 2 split artifacts."""
    root = Path(root_dir)
    cfg = load_feature_config(root / config_path)
    paths = cfg["paths"]

    split_manifest_path = root / paths["split_manifest"]
    if not split_manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found at '{split_manifest_path}'. Run Module 2 pipeline first."
        )
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    parts = split_manifest["partitions"]

    train_path = Path(parts["train"]["output_path"])
    if not train_path.is_absolute() and not train_path.exists():
        train_path = root / parts["train"]["output_path"]
    val_path = Path(parts["val"]["output_path"])
    if not val_path.is_absolute() and not val_path.exists():
        val_path = root / parts["val"]["output_path"]
    test_path = Path(parts["test"]["output_path"])
    if not test_path.is_absolute() and not test_path.exists():
        test_path = root / parts["test"]["output_path"]

    train_df = pd.read_parquet(train_path, engine="pyarrow")
    val_df = pd.read_parquet(val_path, engine="pyarrow")
    test_df = pd.read_parquet(test_path, engine="pyarrow")

    min_train_step = int(train_df["step"].min()) if not train_df.empty else 1
    windows = tuple(int(w) for w in cfg["windows"]["rolling_hours"])
    pipeline = FeatureEngineeringPipeline(
        windows=windows,
        min_history_for_zscore=int(cfg["behavioral"]["min_history_for_zscore"]),
        scale_numeric=bool(cfg["preprocessing"]["scale_numeric"]),
        min_train_step=min_train_step,
    )

    tracemalloc.start()
    t0 = time.perf_counter()

    # Chronological stateful extraction preserving causal state: train -> val -> test
    state = pipeline.create_state()
    train_raw, state = pipeline.transform_dataframe_chronologically(train_df, state=state)
    val_raw, state = pipeline.transform_dataframe_chronologically(val_df, state=state)
    test_raw, state = pipeline.transform_dataframe_chronologically(test_df, state=state)

    # Fit preprocessing strictly on TRAIN data
    preprocessor = FeaturePreprocessor(
        numeric_columns=pipeline.ordered_feature_names,
        scale_numeric=bool(cfg["preprocessing"]["scale_numeric"]),
    ).fit(train_raw, train_df["type"])
    pipeline.preprocessor = preprocessor

    train_proc = preprocessor.transform(train_raw, train_df["type"])
    val_proc = preprocessor.transform(val_raw, val_df["type"])
    test_proc = preprocessor.transform(test_raw, test_df["type"])

    elapsed = round(time.perf_counter() - t0, 3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    out_dir = root / paths["features_output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    prep_dir = root / paths["preprocessing_dir"]
    reports_dir = root / paths["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Save pure feature matrices + separate joinable metadata/targets (zero target leakage!)
    saved_paths: dict[str, str] = {}
    for split_name, out_name, src_df, feat_df in (
        ("train", "train", train_df, train_proc),
        ("val", "validation", val_df, val_proc),
        ("test", "test", test_df, test_proc),
    ):
        feat_path = out_dir / f"{out_name}.parquet"
        feat_df.astype(np.float32).to_parquet(feat_path, index=False, engine="pyarrow")
        saved_paths[f"{out_name}_features"] = str(feat_path)

        meta_df = pd.DataFrame(
            {
                "tx_id": [
                    f"{split_name}_{s}_{idx}" for idx, s in enumerate(src_df["step"].to_numpy())
                ],
                "step": src_df["step"].to_numpy(),
                "nameOrig": src_df["nameOrig"].astype("string").to_numpy(),
                "nameDest": src_df["nameDest"].astype("string").to_numpy(),
                "isFraud": src_df["isFraud"].to_numpy(),
            }
        )
        meta_path = out_dir / f"{out_name}_metadata.parquet"
        meta_df.to_parquet(meta_path, index=False, engine="pyarrow")
        saved_paths[f"{out_name}_metadata"] = str(meta_path)

    prep_artifacts = preprocessor.save_artifacts(prep_dir)
    registry_path = save_registry_json(pipeline.registry, out_dir / "feature_registry.json")
    groups = resolve_feature_groups(pipeline.registry)

    quality_report = compute_feature_quality_report(
        train_raw, train_df["isFraud"], registry_groups=groups
    )
    quality_path = reports_dir / "feature_quality.json"
    quality_path.write_text(json.dumps(quality_report, indent=2), encoding="utf-8")

    figs = render_feature_visualizations(
        train_raw,
        train_df["isFraud"],
        quality_report,
        figures_dir=root / paths["figures_dir"],
        dataset_tag=f"PaySim ({profile_label}) | Train Partition",
    )

    total_tx = len(train_df) + len(val_df) + len(test_df)
    benchmarks = {
        "profile": profile_label,
        "feature_version": cfg["version"],
        "transactions_processed": total_tx,
        "split_counts": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "generated_feature_count": int(train_proc.shape[1]),
        "execution_duration_seconds": elapsed,
        "throughput_tx_per_second": round(total_tx / elapsed, 2) if elapsed > 0 else 0.0,
        "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "state_summary": state.summary(),
        "output_sizes_mb": {
            k: round(Path(p).stat().st_size / (1024 * 1024), 3)
            for k, p in saved_paths.items()
            if k.endswith("_features")
        },
        "measured_at_utc": datetime.now(UTC).isoformat(),
    }
    bench_path = reports_dir / "feature_benchmarks.json"
    bench_path.write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")

    cfg_sha = hashlib.sha256((root / config_path).read_bytes()).hexdigest()
    manifest = {
        "feature_version": cfg["version"],
        "dataset_version": split_manifest["dataset_version"],
        "original_dataset_sha256": split_manifest["source_sha256"],
        "feature_config_sha256": cfg_sha,
        "split_manifest_path": str(split_manifest_path),
        "preprocessing_version": "sklearn-ohe-median-scaler-v1",
        "feature_names_ordered": list(train_proc.columns),
        "feature_count": int(train_proc.shape[1]),
        "row_counts": {
            "train": len(train_proc),
            "validation": len(val_proc),
            "test": len(test_proc),
        },
        "dtypes": {col: "float32" for col in train_proc.columns},
        "profile": profile_label,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paths": {**saved_paths, **prep_artifacts, "feature_registry": str(registry_path)},
        "reports": {
            "quality_report": str(quality_path),
            "benchmarks": str(bench_path),
            "figures": figs,
        },
    }
    manifest_path = out_dir / "feature_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "manifest": manifest,
        "quality": quality_report,
        "benchmarks": benchmarks,
    }
