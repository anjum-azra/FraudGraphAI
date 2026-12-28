"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_app_settings, get_session_factory
from app.core.config import Settings
from app.db.base import utc_now
from app.db.session import check_database_connectivity
from app.schemas.system import HealthResponse, ReadinessDependency, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def liveness(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Return basic process liveness status."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        app_version=settings.app_version,
        timestamp=utc_now(),
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
def readiness(
    settings: Settings = Depends(get_app_settings),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
) -> ReadinessResponse | JSONResponse:
    """Verify database connectivity and return 503 if unavailable."""
    db_ok, db_error = check_database_connectivity(session_factory)
    checks = {
        "database": ReadinessDependency(
            status="up" if db_ok else "down",
            dialect=settings.db_dialect,
            error=db_error,
        )
    }
    payload = ReadinessResponse(
        status="ready" if db_ok else "unavailable",
        checks=checks,
        timestamp=utc_now(),
    )
    if not db_ok:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(mode="json"),
        )
    return payload

