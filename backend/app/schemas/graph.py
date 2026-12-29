"""Pydantic response schemas for Module 6 temporal graph intelligence endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class GraphStatusResponse(BaseModel):
    """Artifact availability and summary metadata for Module 6 graph intelligence."""

    profile: str | None = None
    ready: bool
    dataset_version: str | None = None
    feature_version: str | None = None
    graph_nodes: int | None = None
    graph_agg_edges: int | None = None
    graph_multi_edges: int | None = None
    updated_at_utc: str | None = None
    available_artifacts: dict[str, bool] = Field(default_factory=dict)


class GraphSummaryResponse(BaseModel):
    """Graph size, pattern/ring counts, default sample account, and limitations."""

    updated_at_utc: str
    profile: str
    dataset_version: str
    feature_version: str
    graph_nodes: int
    graph_agg_edges: int
    graph_multi_edges: int
    new_graph_features_count: int
    total_feature_set_e_count: int
    pattern_candidates_count: int
    pattern_counts_by_type: dict[str, int]
    fraud_ring_candidates_count: int
    default_sample_account: str
    index_size_mb: float
    limitations: list[str]


class GraphInvestigationResponse(BaseModel):
    """Bounded multi-hop neighborhood, chronological paths, and graph risk signal."""

    account_id: str
    found: bool
    hops: int
    direction: str
    graph_snapshot_version: str
    graph_risk_signal: float
    graph_risk_disclaimer: str
    connectivity_disclaimer: str
    indicators: list[str]
    relationship_summary: dict[str, Any]
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    chronological_paths: list[dict[str, Any]]
    matched_patterns: list[dict[str, Any]]
    supporting_tx_ids: list[str]
    query_duration_ms: float


class AccountRelationshipsResponse(BaseModel):
    """Account degree, flow volumes, centrality, and top direct counterparties."""

    account_id: str
    found: bool
    graph_snapshot_version: str
    graph_risk_signal: float
    indicators: list[str]
    relationship_summary: dict[str, Any]
    top_counterparties: list[dict[str, Any]]
    matched_patterns: list[dict[str, Any]]


class PaginatedPatternsResponse(BaseModel):
    """Paginated structural transaction pattern candidates."""

    total: int
    limit: int
    offset: int
    items: list[dict[str, Any]]


class PaginatedRingsResponse(BaseModel):
    """Paginated structural fraud ring candidates."""

    total: int
    limit: int
    offset: int
    items: list[dict[str, Any]]


class TransactionEvidenceResponse(BaseModel):
    """Supporting graph feature vector and pattern context for one transaction."""

    tx_id: str
    step: int
    tx_type: str
    amount: float
    nameOrig: str
    nameDest: str
    graph_snapshot_version: str
    graph_risk_signal: float
    indicators: list[str]
    graph_feature_vector: dict[str, float]
    matched_patterns: list[dict[str, Any]]


class GraphFeatureRegistryResponse(BaseModel):
    """Registry of causal Module 6 graph features extending Module 3 into Set E."""

    version: str
    base_feature_count: int
    new_graph_feature_count: int
    total_feature_set_e_count: int
    features: list[dict[str, Any]]


class GraphModelComparisonResponse(BaseModel):
    """Controlled Experiment A-D comparison isolating graph feature lift."""

    base_model: str
    validation_pr_auc_delta_c_to_d: float
    test_pr_auc_delta_c_to_d: float
    extra_test_tp_detected: int
    verdict: str
    experiments: list[dict[str, Any]]


class GraphBenchmarksResponse(BaseModel):
    """Measured Module 6 build, pattern, ML, and query latency benchmarks."""

    profile: str
    graph_feature_build_seconds: float
    pattern_detection_seconds: float
    ml_experiments_seconds: float
    total_pipeline_duration_seconds: float
    peak_traced_memory_mb: float
    sample_investigation_account: str
    sample_investigation_latency_ms: float
    graph_index_size_mb: float
    split_stats: dict[str, Any]
    synthetic_pattern_tests: dict[str, Any] | None = None
    figures: list[str]
    measured_at_utc: str
