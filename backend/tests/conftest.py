"""Pytest fixtures using isolated temporary SQLite databases and test settings."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.security import hash_password
from app.db.models import User, UserRole
from app.main import create_app


@pytest.fixture()
def test_db_url(tmp_path: Path) -> str:
    """Return an isolated temporary SQLite URL for a single test."""
    db_file = tmp_path / "test_fraudgraph.db"
    return f"sqlite:///{db_file.as_posix()}"


@pytest.fixture()
def test_settings(test_db_url: str, tmp_path: Path) -> Settings:
    """Build deterministic isolated test settings."""
    return Settings(
        app_env="test",
        execution_profile="lightweight",
        database_url=test_db_url,
        jwt_secret_key="test-only-jwt-secret-key-at-least-32-chars-long-12345",
        access_token_expire_minutes=15,
        refresh_token_expire_days=7,
        cookie_secure=False,
        cors_origins="http://localhost:5173",
        rate_limit_requests_per_minute=200,
        auth_rate_limit_requests_per_minute=5,
        dataset_artifacts_root=str(tmp_path / "empty_artifacts_root"),
    )


@pytest.fixture()
def migrated_db(test_db_url: str) -> str:
    """Apply real Alembic migrations to the isolated test SQLite database."""
    repo_root = Path(__file__).resolve().parents[2]
    alembic_cfg = Config(str(repo_root / "backend" / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(repo_root / "backend" / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", test_db_url)
    command.upgrade(alembic_cfg, "head")
    return test_db_url


@pytest.fixture()
def client(migrated_db: str, test_settings: Settings) -> Generator[TestClient, None, None]:
    """Create a FastAPI TestClient wired to a freshly migrated isolated SQLite DB."""
    app = create_app(test_settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def db_session_factory(client: TestClient) -> sessionmaker[Session]:
    """Expose the active test application's SQLAlchemy sessionmaker."""
    factory: sessionmaker[Session] = client.app.state.session_factory  # type: ignore[attr-defined]
    return factory


@pytest.fixture()
def seeded_users(db_session_factory: sessionmaker[Session]) -> dict[str, dict[str, str]]:
    """Seed one active admin, analyst, auditor, and one disabled user into the test DB."""
    users_spec = [
        ("admin_user", "admin@example.com", "AdminPass!1234", UserRole.ADMIN.value, True),
        (
            "analyst_user",
            "analyst@example.com",
            "AnalystPass!1234",
            UserRole.ANALYST.value,
            True,
        ),
        (
            "auditor_user",
            "auditor@example.com",
            "AuditorPass!1234",
            UserRole.AUDITOR.value,
            True,
        ),
        (
            "disabled_user",
            "disabled@example.com",
            "DisabledPass!123",
            UserRole.ANALYST.value,
            False,
        ),
    ]
    created: dict[str, dict[str, str]] = {}
    with db_session_factory() as session:
        for username, email, raw_pw, role, is_active in users_spec:
            user = User(
                username=username,
                email=email,
                password_hash=hash_password(raw_pw),
                role=role,
                is_active=is_active,
            )
            session.add(user)
            session.flush()
            created[role if is_active else "disabled"] = {
                "id": user.id,
                "username": username,
                "password": raw_pw,
                "role": role,
            }
        session.commit()
    return created

