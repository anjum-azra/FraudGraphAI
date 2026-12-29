"""Authenticated, read-only dataset analytics endpoints serving Module 2 artifacts."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import enforce_api_rate_limit, get_app_settings, get_current_user
from app.core.config import Settings
from app.db.models import User
from app.schemas.datasets import (
    DatasetQualityResponse,
    DatasetSplitsResponse,
    DatasetStatusResponse,
    DatasetSummaryResponse,
    TemporalAnalysisResponse,
    TransactionTypesResponse,
)
from app.services.dataset_analytics_service import DatasetAnalyticsService

router = APIRouter(
    prefix="/datasets",
    tags=["datasets"],
    dependencies=[Depends(enforce_api_rate_limit)],
)


@router.get("/status", response_model=DatasetStatusResponse)
def get_dataset_status(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> DatasetStatusResponse:
    """Return PaySim ingestion/processing status and available analytical artifacts."""
    return DatasetAnalyticsService(settings).get_status()


@router.get("/summary", response_model=DatasetSummaryResponse)
def get_dataset_summary(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> DatasetSummaryResponse:
    """Return generated dataset overview, imbalance, amount, and graph exploration summary."""
    return DatasetAnalyticsService(settings).get_summary()


@router.get("/quality", response_model=DatasetQualityResponse)
def get_dataset_quality(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> DatasetQualityResponse:
    """Return generated data quality validation counts and simulator observations."""
    return DatasetAnalyticsService(settings).get_quality()


@router.get("/transaction-types", response_model=TransactionTypesResponse)
def get_transaction_types(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> TransactionTypesResponse:
    """Return per-type volume, monetary totals, and within-type fraud rates."""
    return DatasetAnalyticsService(settings).get_transaction_types()


@router.get("/temporal-analysis", response_model=TemporalAnalysisResponse)
def get_temporal_analysis(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> TemporalAnalysisResponse:
    """Return simulated time-step volume and fraud-rate series."""
    return DatasetAnalyticsService(settings).get_temporal_analysis()


@router.get("/splits", response_model=DatasetSplitsResponse)
def get_dataset_splits(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> DatasetSplitsResponse:
    """Return chronological train/validation/test split statistics."""
    return DatasetAnalyticsService(settings).get_splits()
