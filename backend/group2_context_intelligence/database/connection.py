"""
Group 2 Database Connection.

Provides a lightweight SQLite connection layer for Group 2
context-intelligence repositories.

The connection layer is intentionally independent from the
feature-engineering and pipeline modules.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional


# ================================================================
# DEFAULT DATABASE LOCATION
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_DATABASE_PATH = (
    PROJECT_ROOT
    / "database"
    / "group2_context.db"
)


# ================================================================
# DATABASE CONNECTION
# ================================================================

def get_database_path(
    database_path: Optional[str | Path] = None,
) -> Path:
    """
    Resolve the database path.

    Parameters
    ----------
    database_path:
        Optional custom SQLite database path.

    Returns
    -------
    pathlib.Path
        Resolved database path.
    """

    if database_path is None:
        path = DEFAULT_DATABASE_PATH
    else:
        path = Path(database_path)

    path = path.resolve()

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


def get_connection(
    database_path: Optional[str | Path] = None,
) -> sqlite3.Connection:
    """
    Create a SQLite database connection.

    Parameters
    ----------
    database_path:
        Optional custom database path.

    Returns
    -------
    sqlite3.Connection
        SQLite connection.
    """

    path = get_database_path(
        database_path
    )

    connection = sqlite3.connect(
        str(path),
        timeout=30,
    )

    connection.row_factory = sqlite3.Row

    return connection


@contextmanager
def database_connection(
    database_path: Optional[str | Path] = None,
) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager for safe database usage.

    Commits successful transactions and rolls back failed
    transactions.
    """

    connection = get_connection(
        database_path
    )

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def initialize_database(
    database_path: Optional[str | Path] = None,
) -> Path:
    """
    Initialize the SQLite database.

    Creates a lightweight metadata table used to verify that
    the Group 2 database layer is available.
    """

    path = get_database_path(
        database_path
    )

    with database_connection(path) as connection:

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS database_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                component TEXT NOT NULL,
                version TEXT NOT NULL
            )
            """
        )

    return path


def execute(
    query: str,
    parameters: tuple = (),
    database_path: Optional[str | Path] = None,
) -> None:
    """
    Execute a single SQL statement.
    """

    with database_connection(database_path) as connection:

        connection.execute(
            query,
            parameters,
        )


def fetch_all(
    query: str,
    parameters: tuple = (),
    database_path: Optional[str | Path] = None,
) -> list[sqlite3.Row]:
    """
    Execute a query and return all rows.
    """

    with database_connection(database_path) as connection:

        cursor = connection.execute(
            query,
            parameters,
        )

        return cursor.fetchall()


def fetch_one(
    query: str,
    parameters: tuple = (),
    database_path: Optional[str | Path] = None,
) -> Optional[sqlite3.Row]:
    """
    Execute a query and return one row.
    """

    with database_connection(database_path) as connection:

        cursor = connection.execute(
            query,
            parameters,
        )

        return cursor.fetchone()


__all__ = [
    "DEFAULT_DATABASE_PATH",
    "get_database_path",
    "get_connection",
    "database_connection",
    "initialize_database",
    "execute",
    "fetch_all",
    "fetch_one",
]