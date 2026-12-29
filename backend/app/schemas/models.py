"""Pydantic response schemas for read-only Module 4 ML analytics endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ModelStatusResponse(BaseModel):
    """Training artifact availability and summary metadata."""

    profile: str | None = None
    trained: bool
    selected_model_id: str | None = None
    selected_candidate_id: str | None = None
    dataset_version: str | None = None
    feature_version: str | None = None
    updated_at_utc: str | None = None
    available_artifacts: dict[str, bool] = Field(default_factory=dict)


class ModelVersionsResponse(BaseModel):
    """Registered candidate model versions and frozen selected model metadata."""

    profile: str
    dataset_version: str
    feature_version: str
    updated_at_utc: str
    selected_model_id: str
    selected_candidate_id: str
    selected_model: dict[str, Any]
    models: list[dict[str, Any]]


class ModelMetricsResponse(BaseModel):
    """Frozen selected model validation and held-out test metrics plus candidate table."""

    profile: str
    dataset_version: str
    feature_version: str
    selected_model_id: str
    selected_candidate_id: str
    selected_model: dict[str, Any]
    candidate_models: list[dict[str, Any]]


class ModelComparisonResponse(BaseModel):
    """Candidate model comparison table, validation curves, and held-out test curves."""

    dataset_version: str
    feature_version: str
    selection_criterion: str
    selected_candidate_id: str
    selected_model: dict[str, Any]
    models: list[dict[str, Any]]
    validation_curves: dict[str, Any]
    test_curves: dict[str, Any]


class ModelEvaluationResponse(BaseModel):
    """Validation/test error analysis, probability calibration, and confusion reports."""

    selected_model_id: str
    selected_candidate_id: str
    calibration: dict[str, Any]
    error_analysis: dict[str, Any]


class ThresholdAnalysisResponse(BaseModel):
    """Validation-only cost-sensitive threshold sweep and frozen decision cutoff."""

    selection_policy: str
    cost_fp: float
    cost_fn: float
    selected_threshold: float
    selected_validation_metrics: dict[str, Any]
    best_f1_threshold: float
    best_f1_validation_metrics: dict[str, Any]
    default_05_validation_metrics: dict[str, Any]
    sweep: list[dict[str, Any]]


class AblationResponse(BaseModel):
    """Controlled feature-group and shortcut-robustness ablation results."""

    base_model: str
    groups: list[dict[str, Any]]


class ModelBenchmarksResponse(BaseModel):
    """Measured training duration, artifact footprint, and inference P50/P95/P99 latency."""

    profile: str
    total_pipeline_duration_seconds: float
    peak_traced_memory_mb: float
    split_sizes: dict[str, int]
    models: list[dict[str, Any]]
    selected_model_test_latency: dict[str, Any]
    figures: list[str]
    measured_at_utc: str
