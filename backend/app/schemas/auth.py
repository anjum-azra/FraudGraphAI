"""Authentication request and response schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.user import UserResponse


class LoginRequest(BaseModel):
    """Credentials payload for POST /api/v1/auth/login."""

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class RefreshRequest(BaseModel):
    """Optional JSON body refresh token for non-browser API clients."""

    refresh_token: str | None = Field(default=None, min_length=16, max_length=512)


class LogoutRequest(BaseModel):
    """Optional JSON body refresh token for non-browser logout."""

    refresh_token: str | None = Field(default=None, min_length=16, max_length=512)


class TokenResponse(BaseModel):
    """Authentication response containing short-lived JWT access token and user profile."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    csrf_token: str
    user: UserResponse
    issued_at: datetime
