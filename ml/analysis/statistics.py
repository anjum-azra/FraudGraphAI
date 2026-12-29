"""Statistical summaries, correlations, and distribution hypothesis tests."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ml.data.schema import PAYSIM_NUMERIC_COLUMNS


def compute_descriptive_statistics(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute descriptive statistics for numeric PaySim columns."""
    results: dict[str, dict[str, float]] = {}
    for col in PAYSIM_NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        series = df[col].dropna().astype("float64")
        if series.empty:
            continue
        results[col] = {
            "count": float(len(series)),
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std(ddof=1)) if len(series) > 1 else 0.0, 4),
            "min": round(float(series.min()), 4),
            "p25": round(float(series.quantile(0.25)), 4),
            "median": round(float(series.median()), 4),
            "p75": round(float(series.quantile(0.75)), 4),
            "p95": round(float(series.quantile(0.95)), 4),
            "p99": round(float(series.quantile(0.99)), 4),
            "max": round(float(series.max()), 4),
        }
    return results


def compute_numeric_correlations(df: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Compute Pearson and Spearman correlation matrices for numeric columns."""
    cols = [c for c in PAYSIM_NUMERIC_COLUMNS if c in df.columns]
    numeric_df = df[cols].astype("float64")

    pearson_df = numeric_df.corr(method="pearson").fillna(0.0).round(4)
    spearman_df = numeric_df.corr(method="spearman").fillna(0.0).round(4)

    return {
        "pearson": pearson_df.to_dict(),
        "spearman": spearman_df.to_dict(),
    }


def _cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Compute pooled-SD Cohen's d effect size."""
    if len(group_a) < 2 or len(group_b) < 2:
        return 0.0
    var_a = float(np.var(group_a, ddof=1))
    var_b = float(np.var(group_b, ddof=1))
    pooled_num = ((len(group_a) - 1) * var_a) + ((len(group_b) - 1) * var_b)
    pooled_den = len(group_a) + len(group_b) - 2
    if pooled_den <= 0 or pooled_num <= 0:
        return 0.0
    pooled_sd = math.sqrt(pooled_num / pooled_den)
    return float((np.mean(group_a) - np.mean(group_b)) / pooled_sd) if pooled_sd > 0 else 0.0


def compare_fraud_vs_genuine_distributions(df: pd.DataFrame) -> dict[str, Any]:
    """Compare amount & pre-tx balance distributions using non-parametric tests & effect sizes."""
    if "isFraud" not in df.columns:
        return {"available": False, "reason": "isFraud column missing"}

    fraud_mask = df["isFraud"] == 1
    genuine_mask = df["isFraud"] == 0
    n_fraud = int(fraud_mask.sum())
    n_genuine = int(genuine_mask.sum())

    if n_fraud < 2 or n_genuine < 2:
        return {
            "available": False,
            "reason": (
                f"Insufficient observations for group comparison "
                f"(fraud={n_fraud}, genuine={n_genuine})."
            ),
        }

    comparisons: dict[str, Any] = {}
    for col in ("amount", "oldbalanceOrg", "oldbalanceDest"):
        if col not in df.columns:
            continue
        f_vals = df.loc[fraud_mask, col].dropna().to_numpy(dtype="float64")
        g_vals = df.loc[genuine_mask, col].dropna().to_numpy(dtype="float64")
        if len(f_vals) < 2 or len(g_vals) < 2:
            continue

        u_stat, p_val = stats.mannwhitneyu(f_vals, g_vals, alternative="two-sided")
        # Rank-biserial correlation from Mann-Whitney U
        rank_biserial = 1.0 - (2.0 * float(u_stat)) / (len(f_vals) * len(g_vals))
        log_d = _cohens_d(np.log1p(np.maximum(f_vals, 0.0)), np.log1p(np.maximum(g_vals, 0.0)))

        comparisons[col] = {
            "fraud_median": round(float(np.median(f_vals)), 4),
            "genuine_median": round(float(np.median(g_vals)), 4),
            "fraud_mean": round(float(np.mean(f_vals)), 4),
            "genuine_mean": round(float(np.mean(g_vals)), 4),
            "mann_whitney_u": round(float(u_stat), 2),
            "p_value": float(p_val),
            "rank_biserial_effect_size": round(float(rank_biserial), 4),
            "cohens_d_log1p": round(float(log_d), 4),
        }

    return {
        "available": True,
        "comparisons": comparisons,
        "assumptions_and_limitations": [
            "Mann-Whitney U tests distributional shift without assuming normality.",
            (
                "In large datasets, tiny differences yield near-zero p-values; inspect effect "
                "sizes (rank-biserial and Cohen's d) for practical significance."
            ),
            (
                "Statistical correlation or distributional difference does not establish "
                "causal fraud mechanisms."
            ),
        ],
    }
