"""Authentication endpoints: login, refresh rotation, logout, and current profile."""

from __future__ import annotations

from fastapi import APIRouter, Body, Depends, Request, Response, status
from sqlalchemy.orm import Session

from app.api.deps import (
    enforce_api_rate_limit,
    enforce_auth_rate_limit,
    get_app_settings,
    get_client_ip,
    get_current_user,
    get_db,
)
from app.core.config import Settings
from app.core.exceptions import AuthenticationError, AuthorizationError
from app.core.security import verify_csrf_tokens
from app.db.base import utc_now
from app.db.models import User
from app.schemas.auth import LoginRequest, LogoutRequest, RefreshRequest, TokenResponse
from app.schemas.user import UserResponse
from app.services.auth_service import AuthIssueResult, AuthService

router = APIRouter(prefix="/auth", tags=["authentication"])


def _set_auth_cookies(response: Response, result: AuthIssueResult, settings: Settings) -> None:
    max_age = settings.refresh_token_expire_days * 86400
    response.set_cookie(
        key=settings.refresh_cookie_name,
        value=result.raw_refresh_token,
        max_age=max_age,
        httponly=True,
        secure=settings.cookie_secure,
        samesite=settings.cookie_samesite,
        path=settings.api_v1_prefix,
    )
    response.set_cookie(
        key=settings.csrf_cookie_name,
        value=result.csrf_token,
        max_age=max_age,
        httponly=False,
        secure=settings.cookie_secure,
        samesite=settings.cookie_samesite,
        path="/",
    )


def _clear_auth_cookies(response: Response, settings: Settings) -> None:
    response.delete_cookie(key=settings.refresh_cookie_name, path=settings.api_v1_prefix)
    response.delete_cookie(key=settings.csrf_cookie_name, path="/")


@router.post(
    "/login",
    response_model=TokenResponse,
    dependencies=[Depends(enforce_auth_rate_limit)],
)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    """Authenticate user credentials, set HttpOnly refresh cookie, and return access JWT."""
    service = AuthService(db, settings)
    result = service.authenticate_and_issue(
        username=payload.username,
        password=payload.password,
        ip_address=get_client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    _set_auth_cookies(response, result, settings)
    return TokenResponse(
        access_token=result.access_token,
        expires_in=result.expires_in,
        csrf_token=result.csrf_token,
        user=UserResponse.model_validate(result.user),
        issued_at=utc_now(),
    )


@router.post(
    "/refresh",
    response_model=TokenResponse,
    dependencies=[Depends(enforce_api_rate_limit)],
)
def refresh_token(
    request: Request,
    response: Response,
    body: RefreshRequest | None = Body(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    """Rotate refresh token from HttpOnly cookie (with CSRF check) or explicit API payload."""
    cookie_refresh = request.cookies.get(settings.refresh_cookie_name)
    raw_token: str | None = None

    if cookie_refresh:
        csrf_cookie = request.cookies.get(settings.csrf_cookie_name)
        csrf_header = request.headers.get("X-CSRF-Token")
        if not verify_csrf_tokens(csrf_cookie, csrf_header):
            raise AuthorizationError("Invalid or missing CSRF token.")
        raw_token = cookie_refresh
    elif body and body.refresh_token:
        raw_token = body.refresh_token
    else:
        raise AuthenticationError("Refresh token is missing.")

    service = AuthService(db, settings)
    result = service.rotate_refresh_token(
        raw_refresh_token=raw_token,
        ip_address=get_client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    _set_auth_cookies(response, result, settings)
    return TokenResponse(
        access_token=result.access_token,
        expires_in=result.expires_in,
        csrf_token=result.csrf_token,
        user=UserResponse.model_validate(result.user),
        issued_at=utc_now(),
    )


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(enforce_api_rate_limit)],
)
def logout(
    request: Request,
    response: Response,
    body: LogoutRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> Response:
    """Revoke refresh token family, clear auth cookies, and record logout audit event."""
    cookie_refresh = request.cookies.get(settings.refresh_cookie_name)
    if cookie_refresh:
        csrf_cookie = request.cookies.get(settings.csrf_cookie_name)
        csrf_header = request.headers.get("X-CSRF-Token")
        if not verify_csrf_tokens(csrf_cookie, csrf_header):
            raise AuthorizationError("Invalid or missing CSRF token.")
        raw_token: str | None = cookie_refresh
    else:
        raw_token = body.refresh_token if body else None

    service = AuthService(db, settings)
    service.logout(
        raw_refresh_token=raw_token,
        actor=current_user,
        ip_address=get_client_ip(request),
    )
    _clear_auth_cookies(response, settings)
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@router.get(
    "/me",
    response_model=UserResponse,
    dependencies=[Depends(enforce_api_rate_limit)],
)
def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the authenticated user's profile."""
    return UserResponse.model_validate(current_user)

