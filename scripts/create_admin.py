"""Secure CLI utility to bootstrap the initial administrator account without hardcoded secrets."""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

# Allow running from repository root without requiring editable install first
_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.core.exceptions import DuplicateResourceError  # noqa: E402
from app.db.models import UserRole  # noqa: E402
from app.db.session import create_db_engine, create_session_factory, transaction_scope  # noqa: E402
from app.services.user_service import UserService  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for admin user creation."""
    parser = argparse.ArgumentParser(
        description="Create the initial FraudGraph AI administrator account."
    )
    parser.add_argument("--username", required=True, help="Administrator username (>= 3 chars)")
    parser.add_argument("--email", required=True, help="Administrator email address")
    parser.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read password from stdin instead of interactive prompt",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run initial admin creation against the configured database."""
    args = parse_args(argv)
    if args.password_stdin:
        password = sys.stdin.readline().rstrip("\r\n")
    else:
        password = getpass.getpass("Enter administrator password (>= 10 chars): ")
        confirm = getpass.getpass("Confirm administrator password: ")
        if password != confirm:
            print("Error: Passwords do not match.", file=sys.stderr)
            return 1

    if len(password) < 10:
        print("Error: Password must be at least 10 characters long.", file=sys.stderr)
        return 1

    settings = get_settings()
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    try:
        with transaction_scope(factory) as session:
            user = UserService(session).create_user(
                username=args.username,
                email=args.email,
                password=password,
                role=UserRole.ADMIN,
                is_active=True,
                actor=None,
                ip_address="127.0.0.1",
            )
            print(f"Created admin user '{user.username}' (id={user.id}, role={user.role}).")
            return 0
    except DuplicateResourceError as exc:
        print(f"Error: {exc.message}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
