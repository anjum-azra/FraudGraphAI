"""System health, readiness, and metadata schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Liveness endpoint payload."""

    status: str
    app_name: str
    app_version: str
    timestamp: datetime


class ReadinessDependency(BaseModel):
    """Individual dependency readiness check."""

    status: str
    dialect: str | None = None
    error: str | None = None


class ReadinessResponse(BaseModel):
    """Readiness endpoint payload."""

    status: str
    checks: dict[str, ReadinessDependency]
    timestamp: datetime


class ModuleStatusItem(BaseModel):
    """Availability status of an architectural module."""

    key: str
    name: str
    implemented: bool


class SystemInfoResponse(BaseModel):
    """Non-sensitive system configuration and module availability metadata."""

    app_name: str
    app_version: str
    environment: str
    execution_profile: str
    db_dialect: str
    available_modules: list[str]
    planned_modules: list[str]
    modules: list[ModuleStatusItem]
    timestamp: datetime


class WorkspaceSummaryResponse(BaseModel):
    """Analyst workspace status confirming real RBAC connectivity without fake stats."""

    status: str
    role: str
    available_capabilities: list[str]
    notice: str
    timestamp: datetime

