"""Shared schema primitives for pagination and structured errors."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class PaginatedResponse(BaseModel, Generic[T]):
    """Standard paginated response envelope."""

    items: list[T]
    total: int
    limit: int
    offset: int


class ErrorDetail(BaseModel):
    """Field-level validation or error detail."""

    field: str | None = None
    issue: str


class ErrorBody(BaseModel):
    """Structured error body matching docs/API_CONTRACTS.md."""

    code: str
    message: str
    details: list[dict[str, Any]] = []
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Top-level error envelope."""

    error: ErrorBody
