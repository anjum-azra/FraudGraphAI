"""Audit service ensuring sensitive fields are redacted before persistence."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.core.logging import redact_dict, request_id_ctx
from app.db.models import AuditLog, User
from app.repositories.audit_repo import AuditLogRepository


class AuditService:
    """Writes sanitized, immutable audit entries for security and governance events."""

    def __init__(self, session: Session) -> None:
        self.repo = AuditLogRepository(session)

    def record(
        self,
        *,
        action: str,
        resource_type: str,
        outcome: str,
        actor: User | None = None,
        actor_username: str | None = None,
        actor_role: str | None = None,
        resource_id: str | None = None,
        details: dict[str, Any] | None = None,
        ip_address: str | None = None,
    ) -> AuditLog:
        """Persist a sanitized audit event."""
        sanitized_details = redact_dict(details or {})
        return self.repo.append(
            action=action,
            resource_type=resource_type,
            outcome=outcome,
            actor_user_id=actor.id if actor else None,
            actor_username=actor.username if actor else actor_username,
            actor_role=actor.role if actor else actor_role,
            resource_id=resource_id,
            details_json=sanitized_details,
            ip_address=ip_address,
            request_id=request_id_ctx.get(),
        )

    def list_logs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        action: str | None = None,
        outcome: str | None = None,
    ) -> tuple[list[AuditLog], int]:
        """Return paginated audit records."""
        return self.repo.list_logs(limit=limit, offset=offset, action=action, outcome=outcome)

