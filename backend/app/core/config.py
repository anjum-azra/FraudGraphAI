"""Centralized environment-driven configuration for FraudGraph AI."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings validated from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="FraudGraph AI")
    app_version: str = Field(default="0.1.0")
    app_env: Literal["development", "test", "staging", "production"] = Field(
        default="development"
    )
    execution_profile: Literal["lightweight", "advanced"] = Field(default="lightweight")
    api_v1_prefix: str = Field(default="/api/v1")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO"
    )
    frontend_url: str = Field(default="http://localhost:5173")

    # Database
    database_url: str = Field(default="sqlite:///./data/fraudgraph_dev.db")
    db_pool_size: int = Field(default=5, ge=1, le=100)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_echo: bool = Field(default=False)

    # Security & JWT
    jwt_secret_key: str = Field(
        default="CHANGE_ME_DEV_ONLY_REPLACE_WITH_64_CHAR_RANDOM_SECRET"
    )
    jwt_algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=15, ge=1, le=1440)
    refresh_token_expire_days: int = Field(default=7, ge=1, le=90)
    cookie_secure: bool = Field(default=False)
    cookie_samesite: Literal["lax", "strict", "none"] = Field(default="lax")
    csrf_cookie_name: str = Field(default="fg_csrf_token")
    refresh_cookie_name: str = Field(default="fg_refresh_token")

    # CORS & Request Limits
    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173")
    max_request_body_bytes: int = Field(default=1_048_576, ge=1024)

    # Rate Limiting
    rate_limit_requests_per_minute: int = Field(default=120, ge=1)
    auth_rate_limit_requests_per_minute: int = Field(default=10, ge=1)

    # Dataset & Artifact Paths (Module 2)
    dataset_config_path: str = Field(default="configs/data.yaml")
    dataset_artifacts_root: str = Field(default=".")

    @field_validator("api_v1_prefix")
    @classmethod
    def normalize_prefix(cls, value: str) -> str:
        """Ensure API prefix begins with a slash and has no trailing slash."""
        stripped = value.strip()
        if not stripped.startswith("/"):
            stripped = f"/{stripped}"
        return stripped.rstrip("/") or "/api/v1"

    @model_validator(mode="after")
    def validate_security_and_profile(self) -> Settings:
        """Enforce production security invariants and profile/DB consistency."""
        if not self.jwt_secret_key or len(self.jwt_secret_key.strip()) < 32:
            raise ValueError("JWT_SECRET_KEY must be at least 32 characters long.")

        if self.app_env in ("production", "staging"):
            if self.jwt_secret_key.startswith("CHANGE_ME"):
                raise ValueError(
                    "Default placeholder JWT_SECRET_KEY cannot be used in staging/production."
                )
            if not self.cookie_secure:
                raise ValueError("COOKIE_SECURE must be true in staging/production.")
            if "*" in self.cors_origins_list:
                raise ValueError("Wildcard CORS origins are forbidden in staging/production.")

        if self.execution_profile == "advanced" and self.database_url.startswith("sqlite"):
            raise ValueError(
                "Advanced execution profile requires PostgreSQL DATABASE_URL, not SQLite."
            )
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def is_sqlite(self) -> bool:
        """Return True if configured database dialect is SQLite."""
        return self.database_url.startswith("sqlite")

    @property
    def db_dialect(self) -> str:
        """Return safe human-readable database dialect name."""
        return "sqlite" if self.is_sqlite else "postgresql"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application Settings instance."""
    return Settings()

