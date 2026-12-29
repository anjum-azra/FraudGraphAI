"""Pydantic response schemas for read-only Module 5 anomaly analytics endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AnomalyStatusResponse(BaseModel):
    """Anomaly detection artifact availability and summary status."""

    profile: str | None = None
    trained: bool
    selected_detector_id: str | None = None
    selected_candidate_id: str | None = None
    dataset_version: str | None = None
    feature_version: str | None = None
    updated_at_utc: str | None = None
    available_artifacts: dict[str, bool] = Field(default_factory=dict)


class AnomalyVersionsResponse(BaseModel):
    """Registered anomaly detector versions and frozen selected detector metadata."""

    profile: str
    dataset_version: str
    feature_version: str
    updated_at_utc: str
    selected_detector_id: str
    selected_candidate_id: str
    selected_detector: dict[str, Any]
    detectors: list[dict[str, Any]]


class AnomalySummaryResponse(BaseModel):
    """Selected anomaly detector headline metrics, alert counts, and benchmarks."""

    profile: str
    dataset_version: str
    feature_version: str
    selected_detector_id: str
    selected_candidate_id: str
    selected_detector: dict[str, Any]
    split_sizes: dict[str, int]
    total_pipeline_duration_seconds: float
    peak_traced_memory_mb: float
    limitations: list[str]


class AnomalyComparisonResponse(BaseModel):
    """Detector comparison table, validation PR/ROC curves, and feature-group tests."""

    dataset_version: str
    feature_version: str
    selection_criterion: str
    selected_candidate_id: str
    selected_detector: dict[str, Any]
    detectors: list[dict[str, Any]]
    validation_curves: dict[str, Any]
    feature_group_comparison: list[dict[str, Any]]


class AnomalyDistributionsResponse(BaseModel):
    """Normalized anomaly score distributions on Validation and Held-Out Test splits."""

    detector_id: str
    display_name: str
    score_disclaimer: str
    validation: dict[str, Any]
    test: dict[str, Any]


class AnomalyThresholdAnalysisResponse(BaseModel):
    """Training percentile, capacity budget, and validation sweep threshold analysis."""

    selection_reason: str
    cost_fp: float
    cost_fn: float
    max_alert_rate_pct: float
    selected_threshold: float
    selected_validation_metrics: dict[str, Any]
    capacity_budget_metrics: dict[str, Any]
    best_f1_metrics: dict[str, Any]
    training_percentile_strategies: list[dict[str, Any]]
    sweep: list[dict[str, Any]]


class SupervisedVsUnsupervisedResponse(BaseModel):
    """Overlap and incremental benefit between M4 supervised and M5 anomaly detectors."""

    supervised_model: dict[str, Any]
    anomaly_detector: dict[str, Any]
    validation: dict[str, Any] | None = None
    test: dict[str, Any] | None = None


class AnomalyEvaluationResponse(BaseModel):
    """Full Module 5 evaluation: type/step breakdowns, synthetic scenarios, benchmarks."""

    profile: str
    total_pipeline_duration_seconds: float
    peak_traced_memory_mb: float
    split_sizes: dict[str, int]
    selected_detector: dict[str, Any]
    validation_breakdown: dict[str, Any]
    test_breakdown: dict[str, Any]
    novel_behavior_experiments: dict[str, Any]
    limitations: list[str]
    figures: list[str]
    measured_at_utc: str
