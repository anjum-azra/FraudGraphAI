"""Repository for append-only AuditLog persistence and read queries."""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import AuditLog


class AuditLogRepository:
    """Append-only audit log storage and paginated query access."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def append(
        self,
        *,
        action: str,
        resource_type: str,
        outcome: str,
        actor_user_id: str | None = None,
        actor_username: str | None = None,
        actor_role: str | None = None,
        resource_id: str | None = None,
        details_json: dict[str, Any] | None = None,
        ip_address: str | None = None,
        request_id: str | None = None,
    ) -> AuditLog:
        """Append a new immutable audit log entry."""
        entry = AuditLog(
            actor_user_id=actor_user_id,
            actor_username=actor_username,
            actor_role=actor_role,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            outcome=outcome,
            details_json=details_json or {},
            ip_address=ip_address,
            request_id=request_id,
        )
        self.session.add(entry)
        self.session.flush()
        self.session.refresh(entry)
        return entry

    def list_logs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        action: str | None = None,
        outcome: str | None = None,
    ) -> tuple[list[AuditLog], int]:
        """Return paginated audit logs ordered newest first."""
        filters = []
        if action:
            filters.append(AuditLog.action == action)
        if outcome:
            filters.append(AuditLog.outcome == outcome)

        count_stmt = select(func.count(AuditLog.id)).where(*filters)
        total = self.session.scalar(count_stmt) or 0

        stmt = (
            select(AuditLog)
            .where(*filters)
            .order_by(AuditLog.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        items = list(self.session.scalars(stmt).all())
        return items, int(total)
