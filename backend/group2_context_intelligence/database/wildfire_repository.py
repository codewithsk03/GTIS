"""
Wildfire Repository.

Provides SQLite persistence for event-level wildfire / natural-fire
context records used by Group 2.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from .connection import database_connection


WILDFIRE_TABLE = "wildfire_records"

WILDFIRE_COLUMNS = [
    "wildfire_id",
    "event_id",
    "natural_fire_probability",
    "forest_fire_probability",
    "agricultural_burning_probability",
    "fire_spread_signal",
    "burned_area_signal",
    "gwis_signal",
    "post_fire_signal",
    "natural_fire_signal",
    "wildfire_context_score",
    "wildfire_risk_category",
    "evidence_count",
]


class WildfireRepository:
    """Repository for wildfire context records."""

    def __init__(
        self,
        database_path: Optional[str] = None,
    ) -> None:
        self.database_path = database_path
        self.initialize()

    def initialize(self) -> None:
        """Create the wildfire table if it does not exist."""

        with database_connection(
            self.database_path
        ) as connection:

            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {WILDFIRE_TABLE} (

                    wildfire_id TEXT PRIMARY KEY,

                    event_id TEXT NOT NULL UNIQUE,

                    natural_fire_probability REAL,

                    forest_fire_probability REAL,

                    agricultural_burning_probability REAL,

                    fire_spread_signal REAL,

                    burned_area_signal REAL,

                    gwis_signal REAL,

                    post_fire_signal REAL,

                    natural_fire_signal REAL,

                    wildfire_context_score REAL,

                    wildfire_risk_category TEXT,

                    evidence_count INTEGER

                )
                """
            )

    def upsert(
        self,
        record: dict[str, Any],
    ) -> None:
        """Insert or update one wildfire record."""

        if "wildfire_id" not in record:
            raise ValueError(
                "record must contain 'wildfire_id'"
            )

        if "event_id" not in record:
            raise ValueError(
                "record must contain 'event_id'"
            )

        columns = [
            column
            for column in WILDFIRE_COLUMNS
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
            if column != "wildfire_id"
        ]

        if update_columns:

            update_sql = ", ".join(
                f"{column} = excluded.{column}"
                for column in update_columns
            )

            sql = f"""
                INSERT INTO {WILDFIRE_TABLE}
                ({column_sql})
                VALUES ({placeholders})
                ON CONFLICT(wildfire_id)
                DO UPDATE SET
                    {update_sql}
            """

        else:

            sql = f"""
                INSERT OR IGNORE INTO {WILDFIRE_TABLE}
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
        """Insert or update wildfire records from a DataFrame."""

        if not isinstance(
            records,
            pd.DataFrame,
        ):
            raise TypeError(
                "records must be a pandas DataFrame"
            )

        required = {
            "wildfire_id",
            "event_id",
        }

        missing = required - set(records.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if records["wildfire_id"].duplicated().any():
            raise ValueError(
                "wildfire_id values must be unique"
            )

        if records["event_id"].duplicated().any():
            raise ValueError(
                "event_id values must be unique"
            )

        if len(records) == 0:
            return 0

        selected_columns = [
            column
            for column in WILDFIRE_COLUMNS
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
            if column != "wildfire_id"
        ]

        update_sql = ", ".join(
            f"{column} = excluded.{column}"
            for column in update_columns
        )

        sql = f"""
            INSERT INTO {WILDFIRE_TABLE}
            ({column_sql})
            VALUES ({placeholders})
            ON CONFLICT(wildfire_id)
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
        wildfire_id: str,
    ) -> Optional[dict[str, Any]]:
        """Return one wildfire record by ID."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT *
                FROM {WILDFIRE_TABLE}
                WHERE wildfire_id = ?
                """,
                (wildfire_id,),
            )

            row = cursor.fetchone()

        if row is None:
            return None

        return dict(row)

    def get_by_event_id(
        self,
        event_id: str,
    ) -> Optional[dict[str, Any]]:
        """Return wildfire context associated with an event."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT *
                FROM {WILDFIRE_TABLE}
                WHERE event_id = ?
                """,
                (event_id,),
            )

            row = cursor.fetchone()

        if row is None:
            return None

        return dict(row)

    def get_all(self) -> pd.DataFrame:
        """Return all wildfire records."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {WILDFIRE_TABLE}
                ORDER BY wildfire_id
                """,
                connection,
            )

    def get_by_category(
        self,
        category: str,
    ) -> pd.DataFrame:
        """Return records matching a wildfire risk category."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {WILDFIRE_TABLE}
                WHERE wildfire_risk_category = ?
                ORDER BY wildfire_context_score DESC
                """,
                connection,
                params=(category,),
            )

    def get_high_probability(
        self,
        minimum_probability: float = 0.7,
    ) -> pd.DataFrame:
        """Return events with high natural-fire probability."""

        if not 0 <= minimum_probability <= 1:
            raise ValueError(
                "minimum_probability must be between 0 and 1"
            )

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {WILDFIRE_TABLE}
                WHERE natural_fire_probability >= ?
                ORDER BY natural_fire_probability DESC
                """,
                connection,
                params=(minimum_probability,),
            )

    def get_high_context_score(
        self,
        minimum_score: float = 0.7,
    ) -> pd.DataFrame:
        """Return events with strong wildfire context."""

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
                FROM {WILDFIRE_TABLE}
                WHERE wildfire_context_score >= ?
                ORDER BY wildfire_context_score DESC
                """,
                connection,
                params=(minimum_score,),
            )

    def count(self) -> int:
        """Return total number of wildfire records."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM {WILDFIRE_TABLE}
                """
            )

            row = cursor.fetchone()

        return int(row[0])

    def delete(
        self,
        wildfire_id: str,
    ) -> bool:
        """Delete a wildfire record by ID."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                DELETE FROM {WILDFIRE_TABLE}
                WHERE wildfire_id = ?
                """,
                (wildfire_id,),
            )

            return cursor.rowcount > 0


__all__ = [
    "WILDFIRE_TABLE",
    "WILDFIRE_COLUMNS",
    "WildfireRepository",
]