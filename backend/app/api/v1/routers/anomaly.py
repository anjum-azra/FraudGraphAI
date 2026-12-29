"""Authenticated, read-only anomaly detection endpoints serving Module 5 artifacts."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import enforce_api_rate_limit, get_app_settings, get_current_user
from app.core.config import Settings
from app.db.models import User
from app.schemas.anomaly import (
    AnomalyComparisonResponse,
    AnomalyDistributionsResponse,
    AnomalyEvaluationResponse,
    AnomalyStatusResponse,
    AnomalySummaryResponse,
    AnomalyThresholdAnalysisResponse,
    AnomalyVersionsResponse,
    SupervisedVsUnsupervisedResponse,
)
from app.services.anomaly_analytics_service import AnomalyAnalyticsService

router = APIRouter(
    prefix="/anomaly",
    tags=["anomaly"],
    dependencies=[Depends(enforce_api_rate_limit)],
)


@router.get("/status", response_model=AnomalyStatusResponse)
def get_anomaly_status(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> AnomalyStatusResponse:
    """Return Module 5 anomaly detector status and artifact availability."""
    return AnomalyAnalyticsService(settings).get_status()


@router.get("/versions", response_model=AnomalyVersionsResponse)
def get_anomaly_versions(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> AnomalyVersionsResponse:
    """Return registered anomaly detectors and frozen selected detector."""
    return AnomalyAnalyticsService(settings).get_versions()


@router.get("/summary", response_model=AnomalySummaryResponse)
def get_anomaly_summary(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> AnomalySummaryResponse:
    """Return selected anomaly detector summary, split sizes, and limitations."""
    return AnomalyAnalyticsService(settings).get_summary()


@router.get("/comparison", response_model=AnomalyComparisonResponse)
def get_anomaly_comparison(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> AnomalyComparisonResponse:
    """Return detector comparison table, PR/ROC curves, and feature-group comparison."""
    return AnomalyAnalyticsService(settings).get_comparison()


@router.get("/distributions", response_model=AnomalyDistributionsResponse)
def get_anomaly_distributions(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> AnomalyDistributionsResponse:
    """Return normalized anomaly score distributions for Validation and Held-Out Test."""
    return AnomalyAnalyticsService(settings).get_distributions()


@router.get("/threshold-analysis", response_model=AnomalyThresholdAnalysisResponse)
def get_anomaly_threshold_analysis(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> AnomalyThresholdAnalysisResponse:
    """Return percentile, capacity-budget, and validation sweep threshold analysis."""
    return AnomalyAnalyticsService(settings).get_threshold_analysis()


@router.get("/supervised-comparison", response_model=SupervisedVsUnsupervisedResponse)
def get_supervised_comparison(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> SupervisedVsUnsupervisedResponse:
    """Return supervised (M4) vs unsupervised (M5) overlap comparison."""
    return AnomalyAnalyticsService(settings).get_supervised_comparison()


@router.get("/evaluation", response_model=AnomalyEvaluationResponse)
def get_anomaly_evaluation(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> AnomalyEvaluationResponse:
    """Return full evaluation report, synthetic novel scenarios, and benchmarks."""
    return AnomalyAnalyticsService(settings).get_evaluation()
