"""
Flare Repository.

Provides SQLite persistence for flare-intelligence records used
by Group 2.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from .connection import database_connection


FLARE_TABLE = "flare_records"

FLARE_COLUMNS = [
    "flare_id",
    "name",
    "latitude",
    "longitude",
    "source",
    "flare_type",
    "status",
    "routine_flare",
    "anomaly_score",
    "intensity",
    "distance_km",
    "nightfire_signal",
]


class FlareRepository:
    """Repository for flare-intelligence records."""

    def __init__(
        self,
        database_path: Optional[str] = None,
    ) -> None:
        self.database_path = database_path
        self.initialize()

    def initialize(self) -> None:
        """Create the flare table if it does not exist."""

        with database_connection(
            self.database_path
        ) as connection:

            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {FLARE_TABLE} (
                    flare_id TEXT PRIMARY KEY,
                    name TEXT,
                    latitude REAL,
                    longitude REAL,
                    source TEXT,
                    flare_type TEXT,
                    status TEXT,
                    routine_flare INTEGER,
                    anomaly_score REAL,
                    intensity REAL,
                    distance_km REAL,
                    nightfire_signal REAL
                )
                """
            )

    def upsert(
        self,
        flare: dict[str, Any],
    ) -> None:
        """Insert or update one flare record."""

        if "flare_id" not in flare:
            raise ValueError(
                "flare must contain 'flare_id'"
            )

        columns = [
            column
            for column in FLARE_COLUMNS
            if column in flare
        ]

        values = [
            flare.get(column)
            for column in columns
        ]

        placeholders = ", ".join(
            ["?"] * len(columns)
        )

        column_sql = ", ".join(columns)

        update_columns = [
            column
            for column in columns
            if column != "flare_id"
        ]

        if update_columns:

            update_sql = ", ".join(
                f"{column} = excluded.{column}"
                for column in update_columns
            )

            sql = f"""
                INSERT INTO {FLARE_TABLE}
                ({column_sql})
                VALUES ({placeholders})
                ON CONFLICT(flare_id)
                DO UPDATE SET
                    {update_sql}
            """

        else:

            sql = f"""
                INSERT OR IGNORE INTO {FLARE_TABLE}
                ({column_sql})
                VALUES ({placeholders})
            """

        with database_connection(
            self.database_path
        ) as connection:

            connection.execute(
                sql,
                values,
            )

    def upsert_dataframe(
        self,
        flares: pd.DataFrame,
    ) -> int:
        """Insert or update flare records from a DataFrame."""

        if not isinstance(
            flares,
            pd.DataFrame,
        ):
            raise TypeError(
                "flares must be a pandas DataFrame"
            )

        if "flare_id" not in flares.columns:
            raise ValueError(
                "flares must contain 'flare_id'"
            )

        if flares["flare_id"].duplicated().any():
            raise ValueError(
                "flare_id values must be unique"
            )

        if len(flares) == 0:
            return 0

        records = flares[
            [
                column
                for column in FLARE_COLUMNS
                if column in flares.columns
            ]
        ].copy()

        records = records.where(
            pd.notna(records),
            None,
        )

        columns = records.columns.tolist()

        column_sql = ", ".join(columns)

        placeholders = ", ".join(
            ["?"] * len(columns)
        )

        update_columns = [
            column
            for column in columns
            if column != "flare_id"
        ]

        update_sql = ", ".join(
            f"{column} = excluded.{column}"
            for column in update_columns
        )

        sql = f"""
            INSERT INTO {FLARE_TABLE}
            ({column_sql})
            VALUES ({placeholders})
            ON CONFLICT(flare_id)
            DO UPDATE SET
                {update_sql}
        """

        values = [
            tuple(row)
            for row in records.itertuples(
                index=False,
                name=None,
            )
        ]

        with database_connection(
            self.database_path
        ) as connection:

            connection.executemany(
                sql,
                values,
            )

        return len(values)

    def get_by_id(
        self,
        flare_id: str,
    ) -> Optional[dict[str, Any]]:
        """Return one flare by ID."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT *
                FROM {FLARE_TABLE}
                WHERE flare_id = ?
                """,
                (flare_id,),
            )

            row = cursor.fetchone()

        if row is None:
            return None

        return dict(row)

    def get_all(self) -> pd.DataFrame:
        """Return all flare records."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {FLARE_TABLE}
                ORDER BY flare_id
                """,
                connection,
            )

    def get_by_type(
        self,
        flare_type: str,
    ) -> pd.DataFrame:
        """Return flares matching a flare type."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {FLARE_TABLE}
                WHERE flare_type = ?
                ORDER BY flare_id
                """,
                connection,
                params=(flare_type,),
            )

    def get_routine_flares(self) -> pd.DataFrame:
        """Return records classified as routine flares."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {FLARE_TABLE}
                WHERE routine_flare = 1
                ORDER BY flare_id
                """,
                connection,
            )

    def get_anomalous_flares(
        self,
        minimum_score: float = 0.5,
    ) -> pd.DataFrame:
        """Return flares above an anomaly-score threshold."""

        if not 0 <= minimum_score <= 1:
            raise ValueError(
                "minimum_score must be between 0 and 1"
            )

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {FLARE_TABLE}
                WHERE anomaly_score >= ?
                ORDER BY anomaly_score DESC
                """,
                connection,
                params=(minimum_score,),
            )

    def count(self) -> int:
        """Return total number of flare records."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM {FLARE_TABLE}
                """
            )

            row = cursor.fetchone()

        return int(row[0])

    def delete(
        self,
        flare_id: str,
    ) -> bool:
        """Delete a flare record by ID."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                DELETE FROM {FLARE_TABLE}
                WHERE flare_id = ?
                """,
                (flare_id,),
            )

            return cursor.rowcount > 0


__all__ = [
    "FLARE_TABLE",
    "FLARE_COLUMNS",
    "FlareRepository",
]