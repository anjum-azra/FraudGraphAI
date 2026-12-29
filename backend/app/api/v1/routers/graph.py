"""Authenticated, read-only Module 6 graph intelligence & investigation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import enforce_api_rate_limit, get_app_settings, get_current_user
from app.core.config import Settings
from app.db.models import User
from app.schemas.graph import (
    AccountRelationshipsResponse,
    GraphBenchmarksResponse,
    GraphFeatureRegistryResponse,
    GraphInvestigationResponse,
    GraphModelComparisonResponse,
    GraphStatusResponse,
    GraphSummaryResponse,
    PaginatedPatternsResponse,
    PaginatedRingsResponse,
    TransactionEvidenceResponse,
)
from app.services.graph_analytics_service import GraphAnalyticsService

router = APIRouter(
    prefix="/graph",
    tags=["graph"],
    dependencies=[Depends(enforce_api_rate_limit)],
)


@router.get("/status", response_model=GraphStatusResponse)
def get_graph_status(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> GraphStatusResponse:
    """Return Module 6 graph intelligence readiness and artifact status."""
    return GraphAnalyticsService(settings).get_status()


@router.get("/summary", response_model=GraphSummaryResponse)
def get_graph_summary(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> GraphSummaryResponse:
    """Return graph node/edge totals, pattern/ring counts, and limitations."""
    return GraphAnalyticsService(settings).get_summary()


@router.get("/investigate/{account_id}", response_model=GraphInvestigationResponse)
def investigate_account(
    account_id: str,
    hops: int = Query(default=2, ge=1, le=3),
    direction: str = Query(default="both", pattern="^(both|in|out)$"),
    step_min: int | None = Query(default=None, ge=1),
    step_max: int | None = Query(default=None, ge=1),
    tx_type: str | None = Query(default=None),
    min_amount: float = Query(default=0.0, ge=0.0),
    max_nodes: int = Query(default=80, ge=5, le=200),
    max_edges: int = Query(default=200, ge=10, le=500),
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> GraphInvestigationResponse:
    """Explore bounded 1..3-hop neighborhood for a single account."""
    tx_types = {t.strip().upper() for t in tx_type.split(",") if t.strip()} if tx_type else None
    return GraphAnalyticsService(settings).investigate_account(
        account_id=account_id,
        hops=hops,
        direction=direction,
        step_min=step_min,
        step_max=step_max,
        tx_types=tx_types,
        min_amount=min_amount,
        max_nodes=max_nodes,
        max_edges=max_edges,
    )


@router.get("/relationships/{account_id}", response_model=AccountRelationshipsResponse)
def get_account_relationships(
    account_id: str,
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> AccountRelationshipsResponse:
    """Return direct counterparty relationship summary for an account."""
    return GraphAnalyticsService(settings).get_account_relationships(account_id)


@router.get("/patterns", response_model=PaginatedPatternsResponse)
def list_graph_patterns(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    pattern_type: str | None = Query(default=None),
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedPatternsResponse:
    """List paginated suspicious structural pattern candidates."""
    return GraphAnalyticsService(settings).get_patterns(
        limit=limit, offset=offset, pattern_type=pattern_type
    )


@router.get("/rings", response_model=PaginatedRingsResponse)
def list_fraud_ring_candidates(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedRingsResponse:
    """List paginated structural fraud ring candidates."""
    return GraphAnalyticsService(settings).get_rings(limit=limit, offset=offset)


@router.get("/evidence/{tx_id}", response_model=TransactionEvidenceResponse)
def get_transaction_evidence(
    tx_id: str,
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> TransactionEvidenceResponse:
    """Return supporting graph features and pattern hits for a single transaction ID."""
    return GraphAnalyticsService(settings).get_transaction_evidence(tx_id)


@router.get("/feature-registry", response_model=GraphFeatureRegistryResponse)
def get_graph_feature_registry(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> GraphFeatureRegistryResponse:
    """Return causal graph feature registry and Feature Set E dimensionality."""
    return GraphAnalyticsService(settings).get_feature_registry()


@router.get("/model-comparison", response_model=GraphModelComparisonResponse)
def get_graph_model_comparison(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> GraphModelComparisonResponse:
    """Return controlled Experiments A-D graph ML comparison report."""
    return GraphAnalyticsService(settings).get_model_comparison()


@router.get("/benchmarks", response_model=GraphBenchmarksResponse)
def get_graph_benchmarks(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> GraphBenchmarksResponse:
    """Return measured graph build, pattern, ML, and investigation query benchmarks."""
    return GraphAnalyticsService(settings).get_benchmarks()
