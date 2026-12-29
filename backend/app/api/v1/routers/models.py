"""Authenticated, read-only ML model analytics endpoints serving Module 4 artifacts."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import enforce_api_rate_limit, get_app_settings, get_current_user
from app.core.config import Settings
from app.db.models import User
from app.schemas.models import (
    AblationResponse,
    ModelBenchmarksResponse,
    ModelComparisonResponse,
    ModelEvaluationResponse,
    ModelMetricsResponse,
    ModelStatusResponse,
    ModelVersionsResponse,
    ThresholdAnalysisResponse,
)
from app.services.model_analytics_service import ModelAnalyticsService

router = APIRouter(
    prefix="/models",
    tags=["models"],
    dependencies=[Depends(enforce_api_rate_limit)],
)


@router.get("/status", response_model=ModelStatusResponse)
def get_model_status(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> ModelStatusResponse:
    """Return Module 4 model training status and artifact availability."""
    return ModelAnalyticsService(settings).get_status()


@router.get("/versions", response_model=ModelVersionsResponse)
def get_model_versions(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> ModelVersionsResponse:
    """Return trained model versions and selected frozen model metadata."""
    return ModelAnalyticsService(settings).get_versions()


@router.get("/metrics", response_model=ModelMetricsResponse)
def get_model_metrics(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> ModelMetricsResponse:
    """Return validation and held-out test metrics for selected and candidate models."""
    return ModelAnalyticsService(settings).get_metrics()


@router.get("/comparison", response_model=ModelComparisonResponse)
def get_model_comparison(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> ModelComparisonResponse:
    """Return candidate model comparison table and PR/ROC curve samples."""
    return ModelAnalyticsService(settings).get_comparison()


@router.get("/evaluation", response_model=ModelEvaluationResponse)
def get_model_evaluation(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> ModelEvaluationResponse:
    """Return probability calibration report and validation/test error analysis."""
    return ModelAnalyticsService(settings).get_evaluation()


@router.get("/threshold-analysis", response_model=ThresholdAnalysisResponse)
def get_threshold_analysis(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> ThresholdAnalysisResponse:
    """Return validation threshold sweep and FP/FN cost model decision cutoff."""
    return ModelAnalyticsService(settings).get_threshold_analysis()


@router.get("/ablation", response_model=AblationResponse)
def get_model_ablation(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> AblationResponse:
    """Return feature-group ablation results across Groups A–D and robustness subsets."""
    return ModelAnalyticsService(settings).get_ablation()


@router.get("/benchmarks", response_model=ModelBenchmarksResponse)
def get_model_benchmarks(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> ModelBenchmarksResponse:
    """Return training duration, artifact footprint, and inference latency benchmarks."""
    return ModelAnalyticsService(settings).get_benchmarks()
