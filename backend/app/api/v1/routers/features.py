"""Authenticated, read-only feature analytics endpoints serving Module 3 artifacts."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import enforce_api_rate_limit, get_app_settings, get_current_user
from app.core.config import Settings
from app.db.models import User
from app.schemas.features import (
    FeatureBenchmarksResponse,
    FeatureGroupsResponse,
    FeatureQualityResponse,
    FeatureRegistryResponse,
    FeatureStatusResponse,
    FeatureSummaryResponse,
)
from app.services.feature_analytics_service import FeatureAnalyticsService

router = APIRouter(
    prefix="/features",
    tags=["features"],
    dependencies=[Depends(enforce_api_rate_limit)],
)


@router.get("/status", response_model=FeatureStatusResponse)
def get_feature_status(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> FeatureStatusResponse:
    """Return feature generation status and artifact availability."""
    return FeatureAnalyticsService(settings).get_status()


@router.get("/summary", response_model=FeatureSummaryResponse)
def get_feature_summary(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> FeatureSummaryResponse:
    """Return generated feature counts, row counts, and category breakdown."""
    return FeatureAnalyticsService(settings).get_summary()


@router.get("/registry", response_model=FeatureRegistryResponse)
def get_feature_registry(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> FeatureRegistryResponse:
    """Return full versioned feature dictionary."""
    return FeatureAnalyticsService(settings).get_registry()


@router.get("/groups", response_model=FeatureGroupsResponse)
def get_feature_groups(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> FeatureGroupsResponse:
    """Return ablation feature groups (A–E and simulator-robustness variants)."""
    return FeatureAnalyticsService(settings).get_groups()


@router.get("/quality", response_model=FeatureQualityResponse)
def get_feature_quality(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> FeatureQualityResponse:
    """Return training-data feature quality report."""
    return FeatureAnalyticsService(settings).get_quality()


@router.get("/benchmarks", response_model=FeatureBenchmarksResponse)
def get_feature_benchmarks(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> FeatureBenchmarksResponse:
    """Return measured feature-generation latency, throughput, and memory benchmarks."""
    return FeatureAnalyticsService(settings).get_benchmarks()
