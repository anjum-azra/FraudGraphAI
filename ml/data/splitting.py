"""Chronological dataset splitting by complete time-step groups."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class PartitionStats:
    """Summary metrics for a single chronological split partition."""

    name: str
    row_count: int
    row_share: float
    step_min: int
    step_max: int
    unique_steps: int
    fraud_count: int
    genuine_count: int
    fraud_rate: float
    output_path: str


def split_chronologically_by_step(
    df: pd.DataFrame,
    *,
    output_dir: str | Path,
    metadata_dir: str | Path,
    dataset_version: str,
    source_sha256: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    step_col: str = "step",
    target_col: str = "isFraud",
    min_fraud_per_split: int = 1,
) -> dict[str, Any]:
    """Split DataFrame strictly by complete `step` groups without shuffling or leakage."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")

    step_counts = df.groupby(step_col, sort=True).size()
    unique_steps = step_counts.index.to_list()
    if len(unique_steps) < 3:
        raise ValueError(
            f"At least 3 unique '{step_col}' values are required for train/val/test split; "
            f"got {len(unique_steps)}."
        )

    total_rows = int(len(df))
    cum_shares = step_counts.cumsum() / total_rows

    # Choose step index boundaries closest to target cumulative proportions while leaving
    # at least 1 complete step for validation and 1 complete step for test.
    n_steps = len(unique_steps)
    train_end_idx = int((cum_shares - train_ratio).abs().iloc[: n_steps - 2].argmin())
    val_target_cum = train_ratio + val_ratio
    val_search = (cum_shares.iloc[train_end_idx + 1 : n_steps - 1] - val_target_cum).abs()
    val_end_idx = int(val_search.argmin()) + (train_end_idx + 1)

    # Search returns label index on step_counts; map safely to integer positions
    train_cutoff_step = int(unique_steps[unique_steps.index(train_end_idx)] if train_end_idx in unique_steps else unique_steps[0])
    val_cutoff_step = int(unique_steps[unique_steps.index(val_end_idx)] if val_end_idx in unique_steps else unique_steps[-2])

    # Recompute strictly via positional numpy arrays so step IDs don't confuse integer index
    steps_arr = step_counts.index.to_numpy()
    cum_arr = cum_shares.to_numpy()
    pos_train = int((abs(cum_arr[: n_steps - 2] - train_ratio)).argmin())
    pos_val = int((abs(cum_arr[pos_train + 1 : n_steps - 1] - val_target_cum)).argmin()) + pos_train + 1

    train_cutoff_step = int(steps_arr[pos_train])
    val_cutoff_step = int(steps_arr[pos_val])

    train_df = df[df[step_col] <= train_cutoff_step].copy()
    val_df = df[(df[step_col] > train_cutoff_step) & (df[step_col] <= val_cutoff_step)].copy()
    test_df = df[df[step_col] > val_cutoff_step].copy()

    # Invariants: strict chronological separation, zero step overlap, complete coverage
    assert len(train_df) + len(val_df) + len(test_df) == total_rows
    assert int(train_df[step_col].max()) < int(val_df[step_col].min())
    assert int(val_df[step_col].max()) < int(test_df[step_col].min())

    out_dir = Path(output_dir)
    meta_dir = Path(metadata_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    partitions: dict[str, PartitionStats] = {}
    warnings: list[str] = []

    for name, part_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        part_path = out_dir / f"{name}.parquet"
        part_df.to_parquet(part_path, index=False, engine="pyarrow")
        fraud_cnt = int((part_df[target_col] == 1).sum())
        genuine_cnt = int((part_df[target_col] == 0).sum())
        row_cnt = int(len(part_df))
        if fraud_cnt < min_fraud_per_split:
            warnings.append(
                f"Partition '{name}' has {fraud_cnt} fraud rows (< {min_fraud_per_split}). "
                "Consider adjusting step cutoff or expanding sample window."
            )
        partitions[name] = PartitionStats(
            name=name,
            row_count=row_cnt,
            row_share=round(row_cnt / total_rows, 4),
            step_min=int(part_df[step_col].min()),
            step_max=int(part_df[step_col].max()),
            unique_steps=int(part_df[step_col].nunique()),
            fraud_count=fraud_cnt,
            genuine_count=genuine_cnt,
            fraud_rate=round(fraud_cnt / row_cnt, 6) if row_cnt > 0 else 0.0,
            output_path=str(part_path),
        )

    manifest: dict[str, Any] = {
        "dataset_version": dataset_version,
        "source_sha256": source_sha256,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "split_config": {
            "method": "chronological_complete_step_groups",
            "target_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
            "step_column": step_col,
            "target_column": target_col,
            "natural_imbalance_preserved": True,
        },
        "time_boundaries": {
            "train_steps": [partitions["train"].step_min, partitions["train"].step_max],
            "val_steps": [partitions["val"].step_min, partitions["val"].step_max],
            "test_steps": [partitions["test"].step_min, partitions["test"].step_max],
        },
        "partitions": {k: asdict(v) for k, v in partitions.items()},
        "warnings": warnings,
    }

    manifest_path = meta_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
