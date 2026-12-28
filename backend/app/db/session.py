"""Database engine initialization, session lifecycle, and connectivity checks."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    if not database_url.startswith("sqlite:///"):
        return
    raw_path = database_url.removeprefix("sqlite:///")
    if raw_path == ":memory:" or raw_path.startswith("file:"):
        return
    Path(raw_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(settings: Settings) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite (lightweight) or PostgreSQL (advanced)."""
    _ensure_sqlite_parent_dir(settings.database_url)

    engine_kwargs: dict[str, Any] = {
        "echo": settings.db_echo,
        "future": True,
    }

    if settings.is_sqlite:
        engine_kwargs["connect_args"] = {"check_same_thread": False}
        if settings.database_url.endswith(":memory:"):
            engine_kwargs["poolclass"] = StaticPool
    else:
        engine_kwargs["pool_size"] = settings.db_pool_size
        engine_kwargs["max_overflow"] = settings.db_max_overflow
        engine_kwargs["pool_pre_ping"] = True

    engine = create_engine(settings.database_url, **engine_kwargs)

    if settings.is_sqlite:
        is_memory = settings.database_url.endswith(":memory:")

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            if not is_memory:
                cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a configured SQLAlchemy sessionmaker."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def session_scope(session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Yield a transactional database session that rolls back on error (for FastAPI Depends)."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def transaction_scope(session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Context manager yielding a transactional database session for scripts/services."""
    yield from session_scope(session_factory)


def check_database_connectivity(session_factory: sessionmaker[Session]) -> tuple[bool, str | None]:
    """Run a lightweight query to confirm database availability."""
    session = session_factory()
    try:
        session.execute(text("SELECT 1"))
        return True, None
    except Exception as exc:
        return False, exc.__class__.__name__
    finally:
        session.close()

