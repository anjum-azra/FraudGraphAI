"""User administration service with duplicate prevention and audit logging."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.exceptions import DuplicateResourceError, ResourceNotFoundError
from app.core.security import hash_password
from app.db.models import User, UserRole
from app.repositories.user_repo import UserRepository
from app.services.audit_service import AuditService


class UserService:
    """Manages platform users and role/status updates."""

    def __init__(self, session: Session) -> None:
        self.users = UserRepository(session)
        self.audit = AuditService(session)

    def list_users(self, *, limit: int = 50, offset: int = 0) -> tuple[list[User], int]:
        """Return paginated users."""
        return self.users.list_users(limit=limit, offset=offset)

    def create_user(
        self,
        *,
        username: str,
        email: str,
        password: str,
        role: UserRole,
        is_active: bool = True,
        actor: User | None = None,
        ip_address: str | None = None,
    ) -> User:
        """Create a new user after enforcing uniqueness."""
        normalized_username = username.strip()
        normalized_email = email.strip().lower()
        if self.users.get_by_username_or_email(normalized_username, normalized_email) is not None:
            raise DuplicateResourceError("A user with this username or email already exists.")

        created = self.users.create(
            username=normalized_username,
            email=normalized_email,
            password_hash=hash_password(password),
            role=role.value,
            is_active=is_active,
        )

        self.audit.record(
            action="user.created",
            resource_type="user",
            resource_id=created.id,
            outcome="success",
            actor=actor,
            actor_username=actor.username if actor else "cli",
            actor_role=actor.role if actor else "system",
            details={
                "username": created.username,
                "role": created.role,
                "is_active": created.is_active,
            },
            ip_address=ip_address,
        )
        return created

    def update_user(
        self,
        *,
        user_id: str,
        role: UserRole | None,
        is_active: bool | None,
        actor: User,
        ip_address: str | None = None,
    ) -> User:
        """Update role or active status of an existing user."""
        target = self.users.get_by_id(user_id)
        if target is None:
            raise ResourceNotFoundError("User not found.")

        previous = {"role": target.role, "is_active": target.is_active}
        updated = self.users.update(
            target,
            role=role.value if role is not None else None,
            is_active=is_active,
        )

        self.audit.record(
            action="user.updated",
            resource_type="user",
            resource_id=updated.id,
            outcome="success",
            actor=actor,
            details={
                "previous": previous,
                "current": {"role": updated.role, "is_active": updated.is_active},
            },
            ip_address=ip_address,
        )
        return updated
