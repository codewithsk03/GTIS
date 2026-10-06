"""
Industrial Facility Repository.

Provides database operations for industrial facility records used
by Group 2 context intelligence.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Optional

import pandas as pd

from .connection import database_connection


FACILITY_TABLE = "industrial_facilities"


FACILITY_COLUMNS = [
    "facility_id",
    "name",
    "latitude",
    "longitude",
    "facility_type",
    "status",
    "source",
    "capacity",
    "capacity_value",
    "capacity_unit",
    "capacity_mw",
    "capacity_tonnes_per_year",
    "capacity_barrels_per_day",
]


class FacilityRepository:
    """Repository for industrial facility database operations."""

    def __init__(
        self,
        database_path: Optional[str] = None,
    ) -> None:

        self.database_path = database_path

        self.initialize()

    # ================================================================
    # TABLE INITIALIZATION
    # ================================================================

    def initialize(self) -> None:
        """Create the industrial facility table if required."""

        with database_connection(
            self.database_path
        ) as connection:

            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {FACILITY_TABLE} (

                    facility_id TEXT PRIMARY KEY,

                    name TEXT,

                    latitude REAL,

                    longitude REAL,

                    facility_type TEXT,

                    status TEXT,

                    source TEXT,

                    capacity TEXT,

                    capacity_value REAL,

                    capacity_unit TEXT,

                    capacity_mw REAL,

                    capacity_tonnes_per_year REAL,

                    capacity_barrels_per_day REAL
                )
                """
            )

    # ================================================================
    # INSERT / UPSERT
    # ================================================================

    def upsert(
        self,
        facility: dict[str, Any],
    ) -> None:
        """Insert or update one facility."""

        if "facility_id" not in facility:
            raise ValueError(
                "facility must contain 'facility_id'"
            )

        columns = [
            column
            for column in FACILITY_COLUMNS
            if column in facility
        ]

        if "facility_id" not in columns:
            raise ValueError(
                "facility_id is required"
            )

        values = [
            facility.get(column)
            for column in columns
        ]

        placeholders = ", ".join(
            ["?"] * len(columns)
        )

        column_sql = ", ".join(columns)

        update_columns = [
            column
            for column in columns
            if column != "facility_id"
        ]

        if update_columns:

            update_sql = ", ".join(
                f"{column} = excluded.{column}"
                for column in update_columns
            )

            sql = f"""
                INSERT INTO {FACILITY_TABLE}
                ({column_sql})
                VALUES ({placeholders})
                ON CONFLICT(facility_id)
                DO UPDATE SET
                    {update_sql}
            """

        else:

            sql = f"""
                INSERT OR IGNORE INTO {FACILITY_TABLE}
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

    # ================================================================
    # BULK INSERT
    # ================================================================

    def upsert_dataframe(
        self,
        facilities: pd.DataFrame,
    ) -> int:
        """
        Insert or update facilities from a DataFrame.

        Returns the number of processed records.
        """

        if not isinstance(
            facilities,
            pd.DataFrame,
        ):
            raise TypeError(
                "facilities must be a pandas DataFrame"
            )

        if "facility_id" not in facilities.columns:
            raise ValueError(
                "facilities must contain 'facility_id'"
            )

        if facilities["facility_id"].duplicated().any():
            raise ValueError(
                "facility_id values must be unique"
            )

        if len(facilities) == 0:
            return 0

        records = facilities[
            [
                column
                for column in FACILITY_COLUMNS
                if column in facilities.columns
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
            if column != "facility_id"
        ]

        update_sql = ", ".join(
            f"{column} = excluded.{column}"
            for column in update_columns
        )

        sql = f"""
            INSERT INTO {FACILITY_TABLE}
            ({column_sql})
            VALUES ({placeholders})
            ON CONFLICT(facility_id)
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

    # ================================================================
    # GET ONE
    # ================================================================

    def get_by_id(
        self,
        facility_id: str,
    ) -> Optional[dict[str, Any]]:
        """Return one facility by ID."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT *
                FROM {FACILITY_TABLE}
                WHERE facility_id = ?
                """,
                (facility_id,),
            )

            row = cursor.fetchone()

        if row is None:
            return None

        return dict(row)

    # ================================================================
    # GET ALL
    # ================================================================

    def get_all(
        self,
    ) -> pd.DataFrame:
        """Return all facilities as a DataFrame."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {FACILITY_TABLE}
                ORDER BY facility_id
                """,
                connection,
            )

    # ================================================================
    # FILTER BY TYPE
    # ================================================================

    def get_by_type(
        self,
        facility_type: str,
    ) -> pd.DataFrame:
        """Return facilities matching a facility type."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {FACILITY_TABLE}
                WHERE facility_type = ?
                ORDER BY facility_id
                """,
                connection,
                params=(facility_type,),
            )

    # ================================================================
    # FILTER BY STATUS
    # ================================================================

    def get_by_status(
        self,
        status: str,
    ) -> pd.DataFrame:
        """Return facilities matching a status."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {FACILITY_TABLE}
                WHERE status = ?
                ORDER BY facility_id
                """,
                connection,
                params=(status,),
            )

    # ================================================================
    # COUNT
    # ================================================================

    def count(
        self,
    ) -> int:
        """Return total number of stored facilities."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM {FACILITY_TABLE}
                """
            )

            row = cursor.fetchone()

        return int(row[0])

    # ================================================================
    # DELETE
    # ================================================================

    def delete(
        self,
        facility_id: str,
    ) -> bool:
        """Delete a facility by ID."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                DELETE FROM {FACILITY_TABLE}
                WHERE facility_id = ?
                """,
                (facility_id,),
            )

            return cursor.rowcount > 0


__all__ = [
    "FACILITY_TABLE",
    "FACILITY_COLUMNS",
    "FacilityRepository",
]