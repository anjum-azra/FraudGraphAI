"""Pydantic schemas for read-only dataset analytics endpoints (Module 2)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class DatasetStatusResponse(BaseModel):
    """Dataset processing status and artifact availability."""

    dataset_name: str
    display_name: str
    source_url: str
    is_synthetic: bool
    disclosure: str
    raw_dataset_present: bool
    processed: bool
    profile: str | None = None
    source_sha256: str | None = None
    retained_rows: int | None = None
    raw_rows_scanned: int | None = None
    sampling_method: str | None = None
    ingested_at_utc: str | None = None
    available_artifacts: dict[str, bool]


class DatasetOverviewStats(BaseModel):
    """Dataset overview counts without exposing raw individual rows."""

    dataset_label: str
    total_transactions: int
    total_columns: int
    memory_usage_mb: float
    unique_orig_accounts: int
    unique_dest_accounts: int
    step_min: int
    step_max: int
    unique_steps: int
    missing_values_total: int
    duplicate_rows: int
    fraudulent_transactions: int
    genuine_transactions: int
    overall_fraud_rate: float
    overall_fraud_pct: float


class ClassImbalanceStats(BaseModel):
    """Class imbalance summary."""

    genuine_count: int
    fraud_count: int
    fraud_to_genuine_ratio: str
    fraud_prevalence_pct: float
    genuine_pct: float
    why_accuracy_is_misleading: str


class AmountAnalysisStats(BaseModel):
    """Transaction amount descriptive metrics."""

    min: float
    max: float
    mean: float
    median: float
    std: float
    quantiles: dict[str, float]
    high_value_above_p99_count: int
    fraud_amount_mean: float
    fraud_amount_median: float
    genuine_amount_mean: float
    genuine_amount_median: float


class GraphExplorationSummary(BaseModel):
    """Aggregate graph exploration summary without exposing unnecessary raw account IDs."""

    unique_nodes: int
    transaction_edges: int
    unique_account_relationships: int
    repeated_relationship_edges: int
    in_degree_distribution: dict[str, float]
    out_degree_distribution: dict[str, float]
    weakly_connected_components_count: int
    largest_wcc_size: int
    sampling: dict[str, Any]
    interpretation_note: str


class DatasetSummaryResponse(BaseModel):
    """Aggregated EDA summary served from generated artifacts."""

    overview: DatasetOverviewStats
    class_imbalance: ClassImbalanceStats
    amount_analysis: AmountAnalysisStats
    balance_analysis: dict[str, Any]
    graph_exploration: GraphExplorationSummary | None = None


class DatasetQualityResponse(BaseModel):
    """Data quality report counts and categorization."""

    dataset_label: str
    total_rows: int
    total_columns: int
    validation_passed: bool
    hard_error_count: int
    invalid_data: dict[str, Any]
    valid_unusual_data: dict[str, Any]
    potential_fraud_indicators: dict[str, Any]
    simulator_behavior: dict[str, Any]


class TransactionTypeStat(BaseModel):
    """Per-transaction-type volume, amount, and fraud metrics."""

    type: str
    transaction_count: int
    share_of_transactions_pct: float
    total_amount: float
    average_amount: float
    median_amount: float
    fraud_count: int
    within_type_fraud_rate_pct: float
    share_of_all_fraud_pct: float
    fraudulent_amount_sum: float


class TransactionTypesResponse(BaseModel):
    """List of per-type statistics."""

    dataset_label: str
    items: list[TransactionTypeStat]


class TemporalStepPoint(BaseModel):
    """Single simulated hourly step metric point."""

    step: int
    tx_count: int
    fraud_count: int
    fraud_rate_pct: float
    total_amount: float


class TemporalAnalysisResponse(BaseModel):
    """Temporal step series and anomaly step highlights."""

    dataset_label: str
    note: str
    step_count: int
    peak_volume_step: TemporalStepPoint | None = None
    peak_fraud_step: TemporalStepPoint | None = None
    unusual_volume_spike_steps: list[int]
    series: list[TemporalStepPoint]


class SplitPartitionInfo(BaseModel):
    """Chronological split partition summary."""

    name: str
    row_count: int
    row_share: float
    step_min: int
    step_max: int
    unique_steps: int
    fraud_count: int
    genuine_count: int
    fraud_rate: float


class DatasetSplitsResponse(BaseModel):
    """Chronological train/val/test split manifest."""

    dataset_version: str
    source_sha256: str
    created_at_utc: str
    split_config: dict[str, Any]
    time_boundaries: dict[str, list[int]]
    partitions: dict[str, SplitPartitionInfo]
    warnings: list[str]
