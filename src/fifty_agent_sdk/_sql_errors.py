"""Database failures the SQL-backed classes wrap in ``StateStoreError`` (BR-035).

SQLAlchemy wraps a driver's own errors, but not the ones raised while a
connection is being opened: a refused connection, a DNS failure or a timeout
reaches the caller as a plain :class:`OSError`, and asyncpg's
authentication and server-startup errors arrive as asyncpg classes that are
not part of the DB-API hierarchy SQLAlchemy translates.
"""

from __future__ import annotations

import importlib
from typing import Final

from sqlalchemy.exc import SQLAlchemyError


def _backend_errors() -> tuple[type[Exception], ...]:
    """Collect the exception classes, adding asyncpg's when it is installed."""
    errors: list[type[Exception]] = [SQLAlchemyError, OSError]
    try:
        asyncpg = importlib.import_module("asyncpg")
    except ImportError:
        return tuple(errors)
    return (*errors, asyncpg.PostgresError, asyncpg.InterfaceError)


BACKEND_ERRORS: Final[tuple[type[Exception], ...]] = _backend_errors()
"""``except`` tuple for one database operation."""

__all__ = ["BACKEND_ERRORS"]
