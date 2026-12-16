"""Authentication service implementing Argon2id, JWT, and refresh-token rotation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AuthenticationError
from app.core.security import (
    create_access_token,
    create_refresh_token_string,
    generate_csrf_token,
    hash_token,
    verify_password,
)
from app.db.base import utc_now
from app.db.models import User
from app.repositories.auth_repo import RefreshTokenRepository
from app.repositories.user_repo import UserRepository
from app.services.audit_service import AuditService


@dataclass(frozen=True, slots=True)
class AuthIssueResult:
    """Result returned by login or refresh containing issued tokens and user."""

    access_token: str
    expires_in: int
    raw_refresh_token: str
    csrf_token: str
    user: User


class AuthService:
    """Handles login, refresh-token rotation, reuse detection, and logout."""

    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.users = UserRepository(session)
        self.tokens = RefreshTokenRepository(session)
        self.audit = AuditService(session)

    def authenticate_and_issue(
        self,
        *,
        username: str,
        password: str,
        ip_address: str | None,
        user_agent: str | None,
    ) -> AuthIssueResult:
        """Verify credentials, enforce active account, issue tokens, and audit outcome."""
        user = self.users.get_by_username(username.strip())
        if user is None:
            self.audit.record(
                action="auth.login",
                resource_type="auth_session",
                outcome="failure",
                actor_username=username.strip(),
                details={"reason": "unknown_user"},
                ip_address=ip_address,
            )
            self.session.commit()
            raise AuthenticationError("Invalid credentials.")

        if not verify_password(password, user.password_hash):
            self.audit.record(
                action="auth.login",
                resource_type="auth_session",
                outcome="failure",
                actor=user,
                details={"reason": "invalid_password"},
                ip_address=ip_address,
            )
            self.session.commit()
            raise AuthenticationError("Invalid credentials.")

        if not user.is_active:
            self.audit.record(
                action="auth.login",
                resource_type="auth_session",
                outcome="failure",
                actor=user,
                details={"reason": "account_disabled"},
                ip_address=ip_address,
            )
            self.session.commit()
            raise AuthenticationError("Invalid credentials.")

        family_id = str(uuid.uuid4())
        raw_refresh = create_refresh_token_string()
        expires_at = utc_now() + timedelta(days=self.settings.refresh_token_expire_days)
        token_record = self.tokens.create(
            user_id=user.id,
            token_hash=hash_token(raw_refresh),
            token_family_id=family_id,
            expires_at=expires_at,
            ip_address=ip_address,
            user_agent=user_agent,
        )

        access_token, expires_in = create_access_token(
            subject=user.id,
            username=user.username,
            role=user.role,
            settings=self.settings,
        )
        csrf_token = generate_csrf_token()

        self.audit.record(
            action="auth.login",
            resource_type="auth_session",
            resource_id=token_record.id,
            outcome="success",
            actor=user,
            details={"token_family_id": family_id},
            ip_address=ip_address,
        )

        return AuthIssueResult(
            access_token=access_token,
            expires_in=expires_in,
            raw_refresh_token=raw_refresh,
            csrf_token=csrf_token,
            user=user,
        )

    def rotate_refresh_token(
        self,
        *,
        raw_refresh_token: str | None,
        ip_address: str | None,
        user_agent: str | None,
    ) -> AuthIssueResult:
        """Validate and rotate refresh token; revoke entire family on token reuse."""
        if not raw_refresh_token:
            raise AuthenticationError("Refresh token is missing.")

        token_hash = hash_token(raw_refresh_token)
        existing = self.tokens.get_by_hash(token_hash)
        if existing is None:
            self.audit.record(
                action="auth.refresh",
                resource_type="refresh_token",
                outcome="failure",
                details={"reason": "token_not_found"},
                ip_address=ip_address,
            )
            self.session.commit()
            raise AuthenticationError("Invalid or expired refresh token.")

        user = self.users.get_by_id(existing.user_id)
        if existing.revoked_at is not None:
            revoked_count = self.tokens.revoke_family(existing.token_family_id)
            self.audit.record(
                action="auth.refresh_reuse_detected",
                resource_type="refresh_token",
                resource_id=existing.id,
                outcome="failure",
                actor=user,
                details={
                    "token_family_id": existing.token_family_id,
                    "revoked_family_tokens": revoked_count,
                },
                ip_address=ip_address,
            )
            self.session.commit()
            raise AuthenticationError("Refresh token has been revoked.")

        if existing.expires_at <= utc_now():
            self.tokens.mark_revoked(existing)
            self.audit.record(
                action="auth.refresh",
                resource_type="refresh_token",
                resource_id=existing.id,
                outcome="failure",
                actor=user,
                details={"reason": "token_expired"},
                ip_address=ip_address,
            )
            self.session.commit()
            raise AuthenticationError("Invalid or expired refresh token.")

        if user is None or not user.is_active:
            self.tokens.revoke_family(existing.token_family_id)
            self.audit.record(
                action="auth.refresh",
                resource_type="refresh_token",
                resource_id=existing.id,
                outcome="failure",
                actor=user,
                details={"reason": "account_disabled"},
                ip_address=ip_address,
            )
            self.session.commit()
            raise AuthenticationError("Account is unavailable.")

        new_raw_refresh = create_refresh_token_string()
        new_expires_at = utc_now() + timedelta(days=self.settings.refresh_token_expire_days)
        replacement = self.tokens.create(
            user_id=user.id,
            token_hash=hash_token(new_raw_refresh),
            token_family_id=existing.token_family_id,
            expires_at=new_expires_at,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        self.tokens.mark_revoked(existing, replaced_by_token_id=replacement.id)

        access_token, expires_in = create_access_token(
            subject=user.id,
            username=user.username,
            role=user.role,
            settings=self.settings,
        )
        csrf_token = generate_csrf_token()

        self.audit.record(
            action="auth.refresh",
            resource_type="refresh_token",
            resource_id=replacement.id,
            outcome="success",
            actor=user,
            details={"rotated_from_id": existing.id, "token_family_id": existing.token_family_id},
            ip_address=ip_address,
        )

        return AuthIssueResult(
            access_token=access_token,
            expires_in=expires_in,
            raw_refresh_token=new_raw_refresh,
            csrf_token=csrf_token,
            user=user,
        )

    def logout(
        self,
        *,
        raw_refresh_token: str | None,
        actor: User | None,
        ip_address: str | None,
    ) -> None:
        """Revoke the active refresh token family on logout and write an audit event."""
        revoked_family = False
        token_id: str | None = None
        if raw_refresh_token:
            existing = self.tokens.get_by_hash(hash_token(raw_refresh_token))
            if existing is not None:
                token_id = existing.id
                self.tokens.revoke_family(existing.token_family_id)
                revoked_family = True

        self.audit.record(
            action="auth.logout",
            resource_type="auth_session",
            resource_id=token_id,
            outcome="success",
            actor=actor,
            details={"token_revoked": revoked_family},
            ip_address=ip_address,
        )
