"""Immutable audit log read endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import enforce_api_rate_limit, get_db, require_roles
from app.db.models import User, UserRole
from app.schemas.common import PaginatedResponse
from app.schemas.user import AuditLogResponse
from app.services.audit_service import AuditService

router = APIRouter(
    prefix="/audit-logs",
    tags=["audit-logs"],
    dependencies=[Depends(enforce_api_rate_limit)],
)


@router.get("", response_model=PaginatedResponse[AuditLogResponse])
def list_audit_logs(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    action: str | None = Query(default=None, max_length=100),
    outcome: str | None = Query(default=None, max_length=32),
    _: User = Depends(
        require_roles(UserRole.AUDITOR, UserRole.LEAD_INVESTIGATOR, UserRole.ADMIN)
    ),
    db: Session = Depends(get_db),
) -> PaginatedResponse[AuditLogResponse]:
    """Read paginated audit trail entries (auditor, lead_investigator, or admin)."""
    items, total = AuditService(db).list_logs(
        limit=limit, offset=offset, action=action, outcome=outcome
    )
    return PaginatedResponse(
        items=[AuditLogResponse.model_validate(entry) for entry in items],
        total=total,
        limit=limit,
        offset=offset,
    )

