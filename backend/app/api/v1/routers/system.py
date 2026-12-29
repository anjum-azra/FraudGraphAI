"""System metadata and workspace readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import (
    enforce_api_rate_limit,
    get_app_settings,
    get_current_user,
    require_roles,
)
from app.core.config import Settings
from app.db.base import utc_now
from app.db.models import User, UserRole
from app.schemas.system import ModuleStatusItem, SystemInfoResponse, WorkspaceSummaryResponse

router = APIRouter(
    tags=["system"],
    dependencies=[Depends(enforce_api_rate_limit)],
)

_MODULE_CATALOG: list[tuple[str, str, bool]] = [
    ("core", "Core Infrastructure & Configuration", True),
    ("database", "Database & Migrations", True),
    ("auth", "JWT Authentication & Refresh Rotation", True),
    ("rbac", "Role-Based Access Control", True),
    ("audit_logs", "Security & Governance Audit Trail", True),
    ("dataset_eda", "Dataset Ingestion, Validation & EDA (M2)", True),
    ("features", "Point-in-Time Feature Engineering (M3)", True),
    ("models", "Supervised ML Training & Evaluation (M4)", True),
    ("anomaly", "Unsupervised Anomaly Detection (M5)", True),
    ("ingestion", "Transaction Replay Simulator (Future)", False),
    ("graph", "Graph Intelligence & Fraud Ring Detection (M6)", True),
    ("ml_scoring", "ML Models & Combined Risk Scoring (M7)", False),
    ("explainability", "SHAP Explainability & Reports (M6)", False),
    ("mlops", "MLOps Control Plane & Drift Monitor (M8)", False),
]


def _build_system_info(settings: Settings) -> SystemInfoResponse:
    available = [key for key, _, implemented in _MODULE_CATALOG if implemented]
    planned = [key for key, _, implemented in _MODULE_CATALOG if not implemented]
    modules = [
        ModuleStatusItem(key=key, name=name, implemented=implemented)
        for key, name, implemented in _MODULE_CATALOG
    ]
    return SystemInfoResponse(
        app_name=settings.app_name,
        app_version=settings.app_version,
        environment=settings.app_env,
        execution_profile=settings.execution_profile,
        db_dialect=settings.db_dialect,
        available_modules=available,
        planned_modules=planned,
        modules=modules,
        timestamp=utc_now(),
    )


@router.get("/system/info", response_model=SystemInfoResponse)
def get_system_info(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> SystemInfoResponse:
    """Return non-sensitive application metadata and module availability."""
    return _build_system_info(settings)


@router.get("/system/profile", response_model=SystemInfoResponse)
def get_system_profile(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> SystemInfoResponse:
    """Approved alias matching docs/API_CONTRACTS.md (/system/profile)."""
    return _build_system_info(settings)


@router.get("/workspace/summary", response_model=WorkspaceSummaryResponse)
def get_analyst_workspace_summary(
    current_user: User = Depends(
        require_roles(UserRole.ANALYST, UserRole.LEAD_INVESTIGATOR, UserRole.ADMIN)
    ),
) -> WorkspaceSummaryResponse:
    """Role-protected analyst workspace readiness endpoint (no fabricated stats)."""
    return WorkspaceSummaryResponse(
        status="ready",
        role=current_user.role,
        available_capabilities=["session_auth", "system_telemetry"],
        notice=(
            "Fraud detection, transaction replay, and case management modules are "
            "scheduled for Modules 2–8. No fabricated metrics are displayed."
        ),
        timestamp=utc_now(),
    )

