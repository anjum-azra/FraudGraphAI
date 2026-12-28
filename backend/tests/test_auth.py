"""Tests for password hashing, login, refresh rotation/reuse, logout, and rate limiting."""

from __future__ import annotations

from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.security import create_access_token, hash_password, verify_password
from app.db.models import AuditLog, RefreshToken


def test_argon2_password_hashing() -> None:
    """Password hash verifies valid secret and rejects mismatches."""
    raw = "StrongSecret!2026"
    hashed = hash_password(raw)
    assert hashed != raw
    assert hashed.startswith("$argon2")
    assert verify_password(raw, hashed) is True
    assert verify_password("WrongSecret!2026", hashed) is False


def test_login_success_sets_httponly_cookie_and_audits(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
    db_session_factory: sessionmaker[Session],
) -> None:
    """Valid login returns access JWT, sets HttpOnly cookie, and logs audit record."""
    cred = seeded_users["analyst"]
    res = client.post(
        "/api/v1/auth/login",
        json={"username": cred["username"], "password": cred["password"]},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["access_token"]
    assert body["token_type"] == "bearer"
    assert body["user"]["username"] == cred["username"]
    assert body["user"]["role"] == "analyst"
    assert "password_hash" not in body["user"]
    assert "fg_refresh_token" in res.cookies
    assert "fg_csrf_token" in res.cookies

    with db_session_factory() as session:
        tokens = session.scalars(select(RefreshToken)).all()
        assert len(tokens) == 1
        assert tokens[0].token_hash != res.cookies["fg_refresh_token"]
        logs = session.scalars(select(AuditLog).where(AuditLog.action == "auth.login")).all()
        assert len(logs) == 1
        assert logs[0].outcome == "success"


def test_invalid_login_unknown_wrong_pw_and_disabled_user(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
    db_session_factory: sessionmaker[Session],
) -> None:
    """Invalid password, unknown user, and disabled account all return generic 401."""
    # Wrong password
    r1 = client.post(
        "/api/v1/auth/login",
        json={"username": seeded_users["analyst"]["username"], "password": "wrong-password"},
    )
    assert r1.status_code == 401
    assert r1.json()["error"]["code"] == "AUTHENTICATION_ERROR"
    assert r1.json()["error"]["message"] == "Invalid credentials."

    # Unknown user
    r2 = client.post(
        "/api/v1/auth/login",
        json={"username": "nonexistent_user", "password": "some-password"},
    )
    assert r2.status_code == 401
    assert r2.json()["error"]["message"] == "Invalid credentials."

    # Disabled user
    r3 = client.post(
        "/api/v1/auth/login",
        json={
            "username": seeded_users["disabled"]["username"],
            "password": seeded_users["disabled"]["password"],
        },
    )
    assert r3.status_code == 401
    assert r3.json()["error"]["message"] == "Invalid credentials."

    with db_session_factory() as session:
        failed_logs = session.scalars(
            select(AuditLog).where(AuditLog.action == "auth.login", AuditLog.outcome == "failure")
        ).all()
        assert len(failed_logs) == 3


def test_token_validation_missing_invalid_and_expired(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """Protected routes reject missing, malformed, and expired access tokens."""
    assert client.get("/api/v1/auth/me").status_code == 401
    bad_auth = client.get(
        "/api/v1/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"}
    )
    assert bad_auth.status_code == 401

    expired_token, _ = create_access_token(
        subject=seeded_users["analyst"]["id"],
        username=seeded_users["analyst"]["username"],
        role=seeded_users["analyst"]["role"],
        settings=client.app.state.settings,  # type: ignore[attr-defined]
        expires_delta=timedelta(seconds=-10),
    )
    res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
    assert res.status_code == 401
    assert res.json()["error"]["code"] == "TOKEN_EXPIRED"


def test_refresh_rotation_reuse_detection_and_logout(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
    db_session_factory: sessionmaker[Session],
) -> None:
    """Refresh rotates token, blocks CSRF mismatch, revokes family on reuse, and supports logout."""
    cred = seeded_users["analyst"]
    login_res = client.post(
        "/api/v1/auth/login",
        json={"username": cred["username"], "password": cred["password"]},
    )
    assert login_res.status_code == 200
    old_refresh = login_res.cookies["fg_refresh_token"]
    csrf = login_res.cookies["fg_csrf_token"]

    # Cookie refresh without CSRF header must fail with 403
    no_csrf = client.post("/api/v1/auth/refresh")
    assert no_csrf.status_code == 403

    # Valid refresh rotates token
    ref_res = client.post("/api/v1/auth/refresh", headers={"X-CSRF-Token": csrf})
    assert ref_res.status_code == 200
    new_access = ref_res.json()["access_token"]
    new_csrf = ref_res.cookies["fg_csrf_token"]
    new_refresh = ref_res.cookies["fg_refresh_token"]
    assert new_refresh != old_refresh

    # Reusing the old refresh token from a separate client triggers family revocation
    from fastapi.testclient import TestClient as SeparateClient

    with SeparateClient(client.app) as attacker_client:  # type: ignore[arg-type]
        reuse_res = attacker_client.post(
            "/api/v1/auth/refresh", json={"refresh_token": old_refresh}
        )
        assert reuse_res.status_code == 401

    with db_session_factory() as session:
        tokens = session.scalars(select(RefreshToken)).all()
        assert len(tokens) == 2
        assert all(t.revoked_at is not None for t in tokens)

    # Fresh login followed by logout revokes session
    login2 = client.post(
        "/api/v1/auth/login",
        json={"username": cred["username"], "password": cred["password"]},
    )
    assert login2.status_code == 200
    access2 = login2.json()["access_token"]
    csrf2 = login2.cookies["fg_csrf_token"]

    logout_res = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {access2}", "X-CSRF-Token": csrf2},
    )
    assert logout_res.status_code == 204
    # Refreshing after logout must fail
    after_logout = client.post(
        "/api/v1/auth/refresh",
        headers={"X-CSRF-Token": new_csrf},
    )
    assert after_logout.status_code == 401
    assert new_access  # sanity check non-empty


def test_login_rate_limiting(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """Exceeding AUTH_RATE_LIMIT_REQUESTS_PER_MINUTE returns 429 with Retry-After."""
    client.app.state.auth_rate_limiter.reset()  # type: ignore[attr-defined]
    for _ in range(5):
        res = client.post(
            "/api/v1/auth/login",
            json={"username": "nobody", "password": "bad"},
        )
        assert res.status_code == 401

    blocked = client.post(
        "/api/v1/auth/login",
        json={"username": "nobody", "password": "bad"},
    )
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    assert "Retry-After" in blocked.headers
