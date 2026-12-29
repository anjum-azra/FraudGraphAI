"""FastAPI application factory and lifespan management."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.routers import (
    anomaly,
    audit,
    auth,
    datasets,
    features,
    graph,
    health,
    models,
    system,
    users,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.rate_limit import SlidingWindowRateLimiter
from app.db.session import create_db_engine, create_session_factory
from app.middleware.request_context import RequestContextMiddleware

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FraudGraph AI FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    engine = create_db_engine(resolved_settings)
    session_factory = create_session_factory(engine)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncGenerator[None, None]:
        logger.info(
            "Starting %s v%s (%s / %s)",
            resolved_settings.app_name,
            resolved_settings.app_version,
            resolved_settings.app_env,
            resolved_settings.execution_profile,
        )
        yield
        logger.info("Shutting down %s", resolved_settings.app_name)
        app_instance.state.db_engine.dispose()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Explainable Graph-Based Financial Fraud Detection and Risk Intelligence Platform "
            "(Module 1 Foundation)."
        ),
        openapi_url=f"{resolved_settings.api_v1_prefix}/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings
    app.state.db_engine = engine
    app.state.session_factory = session_factory
    app.state.api_rate_limiter = SlidingWindowRateLimiter(
        max_requests=resolved_settings.rate_limit_requests_per_minute, window_seconds=60
    )
    app.state.auth_rate_limiter = SlidingWindowRateLimiter(
        max_requests=resolved_settings.auth_rate_limit_requests_per_minute, window_seconds=60
    )

    app.add_middleware(
        RequestContextMiddleware,
        max_request_body_bytes=resolved_settings.max_request_body_bytes,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-CSRF-Token", "X-Request-ID"],
        expose_headers=[
            "X-Request-ID",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
        ],
    )

    register_exception_handlers(app)

    # Root liveness/readiness probes (Docker & standard health checks)
    app.include_router(health.router)

    # Versioned API v1 routers
    prefix = resolved_settings.api_v1_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(auth.router, prefix=prefix)
    app.include_router(datasets.router, prefix=prefix)
    app.include_router(features.router, prefix=prefix)
    app.include_router(models.router, prefix=prefix)
    app.include_router(anomaly.router, prefix=prefix)
    app.include_router(graph.router, prefix=prefix)
    app.include_router(system.router, prefix=prefix)
    app.include_router(users.router, prefix=prefix)
    app.include_router(audit.router, prefix=prefix)

    return app


app = create_app()

