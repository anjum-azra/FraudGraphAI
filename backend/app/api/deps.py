"""Centralized FastAPI dependencies for DB sessions, auth, RBAC, and rate limiting."""

from __future__ import annotations

from collections.abc import Callable, Generator

import jwt
from fastapi import Depends, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    RateLimitExceededError,
)
from app.core.rate_limit import SlidingWindowRateLimiter
from app.core.security import decode_access_token
from app.db.models import User, UserRole
from app.db.session import session_scope
from app.repositories.user_repo import UserRepository
from app.services.audit_service import AuditService

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    """Retrieve Settings bound to application state."""
    settings: Settings = request.app.state.settings
    return settings


def get_session_factory(request: Request) -> sessionmaker[Session]:
    """Retrieve SQLAlchemy sessionmaker from application state."""
    factory: sessionmaker[Session] = request.app.state.session_factory
    return factory


def get_db(
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
) -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session per request."""
    yield from session_scope(session_factory)


def get_client_ip(request: Request) -> str | None:
    """Resolve client IP from request connection metadata."""
    return request.client.host if request.client else None


def enforce_api_rate_limit(request: Request, response: Response) -> None:
    """Apply standard per-IP API rate limiting and attach quota headers."""
    limiter: SlidingWindowRateLimiter = request.app.state.api_rate_limiter
    ip = get_client_ip(request) or "unknown"
    result = limiter.check(f"api:{ip}")
    headers = {
        "X-RateLimit-Limit": str(result.limit),
        "X-RateLimit-Remaining": str(result.remaining),
        "X-RateLimit-Reset": str(result.reset_seconds),
    }
    if not result.allowed:
        headers["Retry-After"] = str(result.reset_seconds)
        raise RateLimitExceededError(
            "API rate limit exceeded. Please retry later.", headers=headers
        )
    for key, val in headers.items():
        response.headers[key] = val


def enforce_auth_rate_limit(request: Request, response: Response) -> None:
    """Apply stricter per-IP rate limiting to authentication endpoints."""
    limiter: SlidingWindowRateLimiter = request.app.state.auth_rate_limiter
    ip = get_client_ip(request) or "unknown"
    result = limiter.check(f"auth:{ip}")
    headers = {
        "X-RateLimit-Limit": str(result.limit),
        "X-RateLimit-Remaining": str(result.remaining),
        "X-RateLimit-Reset": str(result.reset_seconds),
    }
    if not result.allowed:
        headers["Retry-After"] = str(result.reset_seconds)
        raise RateLimitExceededError(
            "Too many authentication attempts. Please retry later.", headers=headers
        )
    for key, val in headers.items():
        response.headers[key] = val


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> User:
    """Authenticate Bearer JWT access token and return the active User."""
    if credentials is None or not credentials.credentials:
        raise AuthenticationError(
            "Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(credentials.credentials, settings)
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError(
            "Access token has expired.",
            error_code="TOKEN_EXPIRED",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.PyJWTError as exc:
        raise AuthenticationError(
            "Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user_id = str(payload.get("sub", ""))
    user = UserRepository(db).get_by_id(user_id)
    if user is None or not user.is_active:
        raise AuthenticationError(
            "User account is invalid or disabled.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_roles(*allowed_roles: UserRole) -> Callable[..., User]:
    """Return a dependency enforcing RBAC membership and auditing denied attempts."""
    allowed_values = {role.value for role in allowed_roles}

    def _role_guard(
        request: Request,
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> User:
        if current_user.role not in allowed_values:
            AuditService(db).record(
                action="authz.denied",
                resource_type="endpoint",
                resource_id=request.url.path,
                outcome="denied",
                actor=current_user,
                details={"required_roles": sorted(allowed_values), "method": request.method},
                ip_address=get_client_ip(request),
            )
            db.commit()
            raise AuthorizationError("You do not have permission to perform this action.")
        return current_user

    return _role_guard

