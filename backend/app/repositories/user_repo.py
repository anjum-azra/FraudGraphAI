"""Repository for User persistence."""

from __future__ import annotations

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db.models import User


class UserRepository:
    """Encapsulates CRUD queries for User records."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_id(self, user_id: str) -> User | None:
        """Fetch user by primary key."""
        return self.session.get(User, user_id)

    def get_by_username(self, username: str) -> User | None:
        """Fetch user by exact username."""
        stmt = select(User).where(User.username == username)
        return self.session.scalar(stmt)

    def get_by_username_or_email(self, username: str, email: str) -> User | None:
        """Check whether username or email already exists."""
        stmt = select(User).where(or_(User.username == username, User.email == email))
        return self.session.scalar(stmt)

    def list_users(self, *, limit: int = 50, offset: int = 0) -> tuple[list[User], int]:
        """Return paginated users ordered by creation time descending."""
        total = self.session.scalar(select(func.count(User.id))) or 0
        stmt = select(User).order_by(User.created_at.desc()).offset(offset).limit(limit)
        items = list(self.session.scalars(stmt).all())
        return items, int(total)

    def create(
        self,
        *,
        username: str,
        email: str,
        password_hash: str,
        role: str,
        is_active: bool = True,
    ) -> User:
        """Persist a new User record."""
        user = User(
            username=username,
            email=email,
            password_hash=password_hash,
            role=role,
            is_active=is_active,
        )
        self.session.add(user)
        self.session.flush()
        self.session.refresh(user)
        return user

    def update(self, user: User, *, role: str | None = None, is_active: bool | None = None) -> User:
        """Update mutable user attributes."""
        if role is not None:
            user.role = role
        if is_active is not None:
            user.is_active = is_active
        self.session.add(user)
        self.session.flush()
        self.session.refresh(user)
        return user
