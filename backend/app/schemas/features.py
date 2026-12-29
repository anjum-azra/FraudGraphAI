"""Pydantic schemas for read-only feature analytics endpoints (Module 3)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class FeatureStatusResponse(BaseModel):
    """Feature generation availability and provenance metadata."""

    feature_version: str
    generated: bool
    profile: str | None = None
    feature_count: int | None = None
    row_counts: dict[str, int] | None = None
    dataset_version: str | None = None
    original_dataset_sha256: str | None = None
    generated_at_utc: str | None = None
    available_artifacts: dict[str, bool]


class FeatureSummaryResponse(BaseModel):
    """High-level summary of generated feature artifacts and categories."""

    feature_version: str
    feature_count: int
    row_counts: dict[str, int]
    category_counts: dict[str, int]
    preprocessing_version: str
    profile: str


class FeatureRegistryResponse(BaseModel):
    """Complete versioned feature dictionary and metadata."""

    version: str
    feature_count: int
    features: list[dict[str, Any]]


class FeatureGroupsResponse(BaseModel):
    """Ablation feature groups (A, B, C, D, E reserved, and simulator-robustness ablations)."""

    version: str
    groups: dict[str, dict[str, Any]]


class FeatureQualityResponse(BaseModel):
    """Training-partition feature quality diagnostics."""

    partition: str
    row_count: int
    feature_count: int
    missing_value_pct: dict[str, float]
    infinite_value_counts: dict[str, int]
    constant_features: list[str]
    near_constant_features: list[str]
    duplicate_feature_pairs: list[list[str]]
    high_correlation_pairs: list[dict[str, Any]]
    cold_start_stats: dict[str, float]
    group_dimensionality: dict[str, int]
    top_training_spearman_associations: list[dict[str, Any]]
    sample_numeric_distributions: dict[str, dict[str, float]]
    zero_sparsity_pct_top15: dict[str, float]
    note: str


class FeatureBenchmarksResponse(BaseModel):
    """Actual measured performance benchmarks for feature generation."""

    profile: str
    feature_version: str
    transactions_processed: int
    split_counts: dict[str, int]
    generated_feature_count: int
    execution_duration_seconds: float
    throughput_tx_per_second: float
    peak_traced_memory_mb: float
    state_summary: dict[str, Any]
    output_sizes_mb: dict[str, float]
    measured_at_utc: str
