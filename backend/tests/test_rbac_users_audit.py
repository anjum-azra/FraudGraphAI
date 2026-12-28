"""Tests for RBAC, user management, audit redaction, validation, and admin CLI."""

from __future__ import annotations

import io
import json
import logging

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.logging import StructuredJsonFormatter, redact_dict
from app.db.models import AuditLog, User


def _login_as(client: TestClient, username: str, password: str) -> str:
    res = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200
    return str(res.json()["access_token"])


def test_rbac_enforcement_across_roles(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
    db_session_factory: sessionmaker[Session],
) -> None:
    """Admin, analyst, and auditor roles are strictly enforced by backend dependencies."""
    admin_tok = _login_as(
        client, seeded_users["admin"]["username"], seeded_users["admin"]["password"]
    )
    analyst_tok = _login_as(
        client, seeded_users["analyst"]["username"], seeded_users["analyst"]["password"]
    )
    auditor_tok = _login_as(
        client, seeded_users["auditor"]["username"], seeded_users["auditor"]["password"]
    )

    # All authenticated roles can read /auth/me and /system/info
    for tok in (admin_tok, analyst_tok, auditor_tok):
        me_res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok}"})
        assert me_res.status_code == 200
        info_res = client.get("/api/v1/system/info", headers={"Authorization": f"Bearer {tok}"})
        assert info_res.status_code == 200
        assert "core" in info_res.json()["available_modules"]

    # Analyst workspace: analyst & admin allowed; auditor denied (403)
    analyst_ws = client.get(
        "/api/v1/workspace/summary", headers={"Authorization": f"Bearer {analyst_tok}"}
    )
    assert analyst_ws.status_code == 200
    auditor_ws = client.get(
        "/api/v1/workspace/summary", headers={"Authorization": f"Bearer {auditor_tok}"}
    )
    assert auditor_ws.status_code == 403

    # Audit logs: auditor & admin allowed; analyst denied (403)
    auditor_logs = client.get(
        "/api/v1/audit-logs", headers={"Authorization": f"Bearer {auditor_tok}"}
    )
    assert auditor_logs.status_code == 200
    analyst_logs = client.get(
        "/api/v1/audit-logs", headers={"Authorization": f"Bearer {analyst_tok}"}
    )
    assert analyst_logs.status_code == 403

    # User list: admin only
    assert (
        client.get("/api/v1/users", headers={"Authorization": f"Bearer {admin_tok}"}).status_code
        == 200
    )
    assert (
        client.get("/api/v1/users", headers={"Authorization": f"Bearer {analyst_tok}"}).status_code
        == 403
    )

    with db_session_factory() as session:
        denied = session.scalars(select(AuditLog).where(AuditLog.action == "authz.denied")).all()
        assert len(denied) >= 3


def test_user_creation_duplicate_prevention_and_role_update(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """Admin can create and update users; duplicates return 409; invalid payloads return 422."""
    admin_tok = _login_as(
        client, seeded_users["admin"]["username"], seeded_users["admin"]["password"]
    )
    headers = {"Authorization": f"Bearer {admin_tok}"}

    # Validation error structure (short password & bad email)
    bad_res = client.post(
        "/api/v1/users",
        headers=headers,
        json={"username": "u1", "email": "not-an-email", "password": "123", "role": "analyst"},
    )
    assert bad_res.status_code == 422
    err = bad_res.json()["error"]
    assert err["code"] == "VALIDATION_ERROR"
    assert isinstance(err["details"], list) and len(err["details"]) >= 1
    assert err["request_id"]

    # Create new user
    create_res = client.post(
        "/api/v1/users",
        headers=headers,
        json={
            "username": "new_investigator",
            "email": "inv@example.com",
            "password": "Investigator!123",
            "role": "lead_investigator",
        },
    )
    assert create_res.status_code == 201
    created_id = create_res.json()["id"]

    # Duplicate username or email rejected with 409
    dup_res = client.post(
        "/api/v1/users",
        headers=headers,
        json={
            "username": "new_investigator",
            "email": "other@example.com",
            "password": "Investigator!123",
            "role": "analyst",
        },
    )
    assert dup_res.status_code == 409
    assert dup_res.json()["error"]["code"] == "DUPLICATE_RESOURCE"

    # Update role & active flag
    patch_res = client.patch(
        f"/api/v1/users/{created_id}",
        headers=headers,
        json={"role": "auditor", "is_active": False},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["role"] == "auditor"
    assert patch_res.json()["is_active"] is False


def test_sensitive_data_redaction_in_logs_and_audit() -> None:
    """Ensure passwords, tokens, and Authorization headers are redacted."""
    raw = {
        "username": "alice",
        "password": "super-secret-password",
        "authorization": "Bearer abc.def.ghi",
        "nested": {"refresh_token": "tok-123", "safe": "ok"},
    }
    redacted = redact_dict(raw)
    assert redacted["password"] == "[REDACTED]"
    assert redacted["authorization"] == "[REDACTED]"
    assert redacted["nested"]["refresh_token"] == "[REDACTED]"
    assert redacted["nested"]["safe"] == "ok"

    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Header Bearer secret_jwt_token_value",
        args=(),
        exc_info=None,
    )
    formatted = json.loads(formatter.format(record))
    assert "secret_jwt_token_value" not in formatted["message"]
    assert "[REDACTED]" in formatted["message"]


def test_create_admin_cli_script(
    migrated_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify scripts/create_admin.py creates an admin user securely without hardcoded defaults."""
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from scripts import create_admin

    monkeypatch.setenv("DATABASE_URL", migrated_db)
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-jwt-secret-key-at-least-32-chars-long-12345")
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(sys, "stdin", io.StringIO("SecureCliAdmin!999\n"))

    exit_code = create_admin.main(
        ["--username", "cli_admin", "--email", "cli_admin@example.com", "--password-stdin"]
    )
    assert exit_code == 0

    from app.db.session import create_db_engine, create_session_factory

    engine = create_db_engine(get_settings())
    factory = create_session_factory(engine)
    with factory() as session:
        user = session.scalar(select(User).where(User.username == "cli_admin"))
        assert user is not None
        assert user.role == "admin"
    engine.dispose()
    get_settings.cache_clear()
