"""Admin-only user management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.orm import Session

from app.api.deps import enforce_api_rate_limit, get_client_ip, get_db, require_roles
from app.db.models import User, UserRole
from app.schemas.common import PaginatedResponse
from app.schemas.user import UserCreateRequest, UserResponse, UserUpdateRequest
from app.services.user_service import UserService

router = APIRouter(
    prefix="/users",
    tags=["users"],
    dependencies=[Depends(enforce_api_rate_limit)],
)


@router.get("", response_model=PaginatedResponse[UserResponse])
def list_users(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> PaginatedResponse[UserResponse]:
    """List platform users (admin only)."""
    items, total = UserService(db).list_users(limit=limit, offset=offset)
    return PaginatedResponse(
        items=[UserResponse.model_validate(u) for u in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: UserCreateRequest,
    request: Request,
    actor: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> UserResponse:
    """Create a new platform user with assigned role (admin only)."""
    created = UserService(db).create_user(
        username=payload.username,
        email=str(payload.email),
        password=payload.password,
        role=payload.role,
        is_active=payload.is_active,
        actor=actor,
        ip_address=get_client_ip(request),
    )
    return UserResponse.model_validate(created)


@router.patch("/{user_id}", response_model=UserResponse)
def update_user(
    user_id: str,
    payload: UserUpdateRequest,
    request: Request,
    actor: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> UserResponse:
    """Update a user's role or active status (admin only)."""
    updated = UserService(db).update_user(
        user_id=user_id,
        role=payload.role,
        is_active=payload.is_active,
        actor=actor,
        ip_address=get_client_ip(request),
    )
    return UserResponse.model_validate(updated)

