"""
Land-use Repository.

Provides SQLite persistence for event-level land-use context
records used by Group 2.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from .connection import database_connection


LANDUSE_TABLE = "land_use_records"

LANDUSE_COLUMNS = [
    "landuse_id",
    "event_id",
    "land_use_class",
    "industrial_fraction",
    "mining_fraction",
    "agricultural_fraction",
    "forest_fraction",
    "vegetation_fraction",
    "urban_fraction",
    "residential_fraction",
    "commercial_fraction",
    "bare_fraction",
    "water_fraction",
    "industrial_land_use_signal",
    "natural_land_use_signal",
    "land_use_context_score",
    "thermal_landuse_correlation",
    "land_use_confidence",
]


class LanduseRepository:
    """Repository for land-use context records."""

    def __init__(
        self,
        database_path: Optional[str] = None,
    ) -> None:
        self.database_path = database_path
        self.initialize()

    def initialize(self) -> None:
        """Create the land-use table if it does not exist."""

        with database_connection(
            self.database_path
        ) as connection:

            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {LANDUSE_TABLE} (

                    landuse_id TEXT PRIMARY KEY,

                    event_id TEXT NOT NULL UNIQUE,

                    land_use_class TEXT,

                    industrial_fraction REAL,

                    mining_fraction REAL,

                    agricultural_fraction REAL,

                    forest_fraction REAL,

                    vegetation_fraction REAL,

                    urban_fraction REAL,

                    residential_fraction REAL,

                    commercial_fraction REAL,

                    bare_fraction REAL,

                    water_fraction REAL,

                    industrial_land_use_signal REAL,

                    natural_land_use_signal REAL,

                    land_use_context_score REAL,

                    thermal_landuse_correlation REAL,

                    land_use_confidence REAL
                )
                """
            )

    def upsert(
        self,
        record: dict[str, Any],
    ) -> None:
        """Insert or update one land-use record."""

        if "landuse_id" not in record:
            raise ValueError(
                "record must contain 'landuse_id'"
            )

        if "event_id" not in record:
            raise ValueError(
                "record must contain 'event_id'"
            )

        columns = [
            column
            for column in LANDUSE_COLUMNS
            if column in record
        ]

        values = [
            record.get(column)
            for column in columns
        ]

        placeholders = ", ".join(
            ["?"] * len(columns)
        )

        column_sql = ", ".join(columns)

        update_columns = [
            column
            for column in columns
            if column != "landuse_id"
        ]

        if update_columns:

            update_sql = ", ".join(
                f"{column} = excluded.{column}"
                for column in update_columns
            )

            sql = f"""
                INSERT INTO {LANDUSE_TABLE}
                ({column_sql})
                VALUES ({placeholders})
                ON CONFLICT(landuse_id)
                DO UPDATE SET
                    {update_sql}
            """

        else:

            sql = f"""
                INSERT OR IGNORE INTO {LANDUSE_TABLE}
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
        records: pd.DataFrame,
    ) -> int:
        """Insert or update land-use records from a DataFrame."""

        if not isinstance(
            records,
            pd.DataFrame,
        ):
            raise TypeError(
                "records must be a pandas DataFrame"
            )

        required = {
            "landuse_id",
            "event_id",
        }

        missing = required - set(records.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if records["landuse_id"].duplicated().any():
            raise ValueError(
                "landuse_id values must be unique"
            )

        if records["event_id"].duplicated().any():
            raise ValueError(
                "event_id values must be unique"
            )

        if len(records) == 0:
            return 0

        selected_columns = [
            column
            for column in LANDUSE_COLUMNS
            if column in records.columns
        ]

        data = records[
            selected_columns
        ].copy()

        data = data.where(
            pd.notna(data),
            None,
        )

        columns = data.columns.tolist()

        column_sql = ", ".join(columns)

        placeholders = ", ".join(
            ["?"] * len(columns)
        )

        update_columns = [
            column
            for column in columns
            if column != "landuse_id"
        ]

        update_sql = ", ".join(
            f"{column} = excluded.{column}"
            for column in update_columns
        )

        sql = f"""
            INSERT INTO {LANDUSE_TABLE}
            ({column_sql})
            VALUES ({placeholders})
            ON CONFLICT(landuse_id)
            DO UPDATE SET
                {update_sql}
        """

        values = [
            tuple(row)
            for row in data.itertuples(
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
        landuse_id: str,
    ) -> Optional[dict[str, Any]]:
        """Return one land-use record by ID."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT *
                FROM {LANDUSE_TABLE}
                WHERE landuse_id = ?
                """,
                (landuse_id,),
            )

            row = cursor.fetchone()

        if row is None:
            return None

        return dict(row)

    def get_by_event_id(
        self,
        event_id: str,
    ) -> Optional[dict[str, Any]]:
        """Return the land-use context associated with an event."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT *
                FROM {LANDUSE_TABLE}
                WHERE event_id = ?
                """,
                (event_id,),
            )

            row = cursor.fetchone()

        if row is None:
            return None

        return dict(row)

    def get_all(self) -> pd.DataFrame:
        """Return all land-use records."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {LANDUSE_TABLE}
                ORDER BY landuse_id
                """,
                connection,
            )

    def get_by_class(
        self,
        land_use_class: str,
    ) -> pd.DataFrame:
        """Return records matching a land-use class."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {LANDUSE_TABLE}
                WHERE land_use_class = ?
                ORDER BY landuse_id
                """,
                connection,
                params=(land_use_class,),
            )

    def get_industrial_context(
        self,
        minimum_score: float = 0.5,
    ) -> pd.DataFrame:
        """Return records with significant industrial signal."""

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
                FROM {LANDUSE_TABLE}
                WHERE industrial_land_use_signal >= ?
                ORDER BY industrial_land_use_signal DESC
                """,
                connection,
                params=(minimum_score,),
            )

    def get_natural_context(
        self,
        minimum_score: float = 0.5,
    ) -> pd.DataFrame:
        """Return records with significant natural-fire signal."""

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
                FROM {LANDUSE_TABLE}
                WHERE natural_land_use_signal >= ?
                ORDER BY natural_land_use_signal DESC
                """,
                connection,
                params=(minimum_score,),
            )

    def count(self) -> int:
        """Return total number of land-use records."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM {LANDUSE_TABLE}
                """
            )

            row = cursor.fetchone()

        return int(row[0])

    def delete(
        self,
        landuse_id: str,
    ) -> bool:
        """Delete a land-use record by ID."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                DELETE FROM {LANDUSE_TABLE}
                WHERE landuse_id = ?
                """,
                (landuse_id,),
            )

            return cursor.rowcount > 0


__all__ = [
    "LANDUSE_TABLE",
    "LANDUSE_COLUMNS",
    "LanduseRepository",
]