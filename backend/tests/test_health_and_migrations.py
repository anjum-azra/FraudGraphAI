"""Tests for health, readiness, database migrations, and system info endpoints."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect


def test_alembic_upgrade_and_downgrade(tmp_path: Path) -> None:
    """Verify Alembic creates and cleanly tears down Module 1 tables."""
    db_file = tmp_path / "migration_check.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    repo_root = Path(__file__).resolve().parents[2]
    cfg = Config(str(repo_root / "backend" / "alembic.ini"))
    cfg.set_main_option("script_location", str(repo_root / "backend" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "head")
    from sqlalchemy import create_engine

    engine = create_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    assert {"users", "refresh_tokens", "audit_logs", "alembic_version"}.issubset(tables)

    command.downgrade(cfg, "base")
    tables_after = set(inspect(engine).get_table_names())
    assert "users" not in tables_after
    assert "refresh_tokens" not in tables_after
    assert "audit_logs" not in tables_after
    engine.dispose()


def test_health_and_readiness_endpoints(client: TestClient) -> None:
    """Health and readiness endpoints return expected payloads and request IDs."""
    health = client.get("/health")
    assert health.status_code == 200
    assert health.headers.get("X-Request-ID")
    assert health.json()["status"] == "ok"

    v1_health = client.get("/api/v1/health")
    assert v1_health.status_code == 200
    assert v1_health.json()["status"] == "ok"

    ready = client.get("/ready")
    assert ready.status_code == 200
    ready_json = ready.json()
    assert ready_json["status"] == "ready"
    assert ready_json["checks"]["database"]["status"] == "up"
    assert ready_json["checks"]["database"]["dialect"] == "sqlite"


def test_readiness_returns_503_when_db_unavailable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch  # type: ignore[name-defined]
) -> None:
    """Readiness returns 503 without leaking secrets when DB check fails."""
    from app.api.v1.routers import health as health_router

    monkeypatch.setattr(
        health_router,
        "check_database_connectivity",
        lambda _factory: (False, "OperationalError"),
    )
    res = client.get("/ready")
    assert res.status_code == 503
    body = res.json()
    assert body["status"] == "unavailable"
    assert body["checks"]["database"]["status"] == "down"
