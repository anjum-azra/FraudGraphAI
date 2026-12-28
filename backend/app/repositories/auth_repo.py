"""Repository for hashed RefreshToken persistence and family revocation."""

from __future__ import annotations

from datetime import datetime
from typing import Any, cast

from sqlalchemy import CursorResult, select, update
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import RefreshToken


class RefreshTokenRepository:
    """Encapsulates refresh-token storage, rotation, and revocation."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_hash(self, token_hash: str) -> RefreshToken | None:
        """Look up a refresh token record by its SHA-256 hash."""
        stmt = select(RefreshToken).where(RefreshToken.token_hash == token_hash)
        return self.session.scalar(stmt)

    def create(
        self,
        *,
        user_id: str,
        token_hash: str,
        token_family_id: str,
        expires_at: datetime,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> RefreshToken:
        """Create a new refresh token record."""
        record = RefreshToken(
            user_id=user_id,
            token_hash=token_hash,
            token_family_id=token_family_id,
            expires_at=expires_at,
            ip_address=ip_address,
            user_agent=user_agent[:255] if user_agent else None,
        )
        self.session.add(record)
        self.session.flush()
        self.session.refresh(record)
        return record

    def mark_revoked(
        self, token: RefreshToken, *, replaced_by_token_id: str | None = None
    ) -> None:
        """Revoke an individual refresh token."""
        token.revoked_at = utc_now()
        if replaced_by_token_id is not None:
            token.replaced_by_token_id = replaced_by_token_id
        self.session.add(token)
        self.session.flush()

    def revoke_family(self, token_family_id: str) -> int:
        """Revoke all active refresh tokens within a token family (reuse defense)."""
        now = utc_now()
        stmt = (
            update(RefreshToken)
            .where(
                RefreshToken.token_family_id == token_family_id,
                RefreshToken.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
        result = cast(CursorResult[Any], self.session.execute(stmt))
        self.session.flush()
        return int(result.rowcount or 0)

