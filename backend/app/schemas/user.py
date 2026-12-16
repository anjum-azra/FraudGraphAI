"""User and audit log schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, EmailStr, Field

from app.db.models import UserRole


class UserResponse(BaseModel):
    """Public-safe representation of a platform user (never exposes password_hash)."""

    id: str
    username: str
    email: EmailStr
    role: UserRole
    is_active: bool
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class UserCreateRequest(BaseModel):
    """Admin-only user creation payload."""

    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    role: UserRole = UserRole.ANALYST
    is_active: bool = True


class UserUpdateRequest(BaseModel):
    """Admin-only partial user update payload."""

    role: UserRole | None = None
    is_active: bool | None = None


class AuditLogResponse(BaseModel):
    """Audit log entry returned by GET /api/v1/audit-logs."""

    id: str
    actor_user_id: str | None
    actor_username: str | None
    actor_role: str | None
    action: str
    resource_type: str
    resource_id: str | None
    outcome: str
    details_json: dict[str, Any]
    ip_address: str | None
    request_id: str | None
    created_at: datetime

    model_config = {"from_attributes": True}
