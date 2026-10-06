"""
Weather Repository.

Provides SQLite persistence for event-level weather context
records used by Group 2.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from .connection import database_connection


WEATHER_TABLE = "weather_records"

WEATHER_COLUMNS = [
    "weather_id",
    "event_id",
    "observation_time",
    "temperature_c",
    "relative_humidity",
    "precipitation_mm",
    "wind_speed_mps",
    "wind_direction_deg",
    "wind_u_mps",
    "wind_v_mps",
    "surface_pressure_hpa",
    "soil_moisture",
    "fire_weather_score",
    "weather_risk_category",
]


class WeatherRepository:
    """Repository for weather context records."""

    def __init__(
        self,
        database_path: Optional[str] = None,
    ) -> None:
        self.database_path = database_path
        self.initialize()

    def initialize(self) -> None:
        """Create the weather table if it does not exist."""

        with database_connection(
            self.database_path
        ) as connection:

            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {WEATHER_TABLE} (

                    weather_id TEXT PRIMARY KEY,

                    event_id TEXT NOT NULL UNIQUE,

                    observation_time TEXT,

                    temperature_c REAL,

                    relative_humidity REAL,

                    precipitation_mm REAL,

                    wind_speed_mps REAL,

                    wind_direction_deg REAL,

                    wind_u_mps REAL,

                    wind_v_mps REAL,

                    surface_pressure_hpa REAL,

                    soil_moisture REAL,

                    fire_weather_score REAL,

                    weather_risk_category TEXT
                )
                """
            )

    def upsert(
        self,
        record: dict[str, Any],
    ) -> None:
        """Insert or update one weather record."""

        if "weather_id" not in record:
            raise ValueError(
                "record must contain 'weather_id'"
            )

        if "event_id" not in record:
            raise ValueError(
                "record must contain 'event_id'"
            )

        columns = [
            column
            for column in WEATHER_COLUMNS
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
            if column != "weather_id"
        ]

        if update_columns:

            update_sql = ", ".join(
                f"{column} = excluded.{column}"
                for column in update_columns
            )

            sql = f"""
                INSERT INTO {WEATHER_TABLE}
                ({column_sql})
                VALUES ({placeholders})
                ON CONFLICT(weather_id)
                DO UPDATE SET
                    {update_sql}
            """

        else:

            sql = f"""
                INSERT OR IGNORE INTO {WEATHER_TABLE}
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
        """Insert or update weather records from a DataFrame."""

        if not isinstance(
            records,
            pd.DataFrame,
        ):
            raise TypeError(
                "records must be a pandas DataFrame"
            )

        required = {
            "weather_id",
            "event_id",
        }

        missing = required - set(records.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if records["weather_id"].duplicated().any():
            raise ValueError(
                "weather_id values must be unique"
            )

        if records["event_id"].duplicated().any():
            raise ValueError(
                "event_id values must be unique"
            )

        if len(records) == 0:
            return 0

        selected_columns = [
            column
            for column in WEATHER_COLUMNS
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
            if column != "weather_id"
        ]

        update_sql = ", ".join(
            f"{column} = excluded.{column}"
            for column in update_columns
        )

        sql = f"""
            INSERT INTO {WEATHER_TABLE}
            ({column_sql})
            VALUES ({placeholders})
            ON CONFLICT(weather_id)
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
        weather_id: str,
    ) -> Optional[dict[str, Any]]:
        """Return one weather record by ID."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT *
                FROM {WEATHER_TABLE}
                WHERE weather_id = ?
                """,
                (weather_id,),
            )

            row = cursor.fetchone()

        if row is None:
            return None

        return dict(row)

    def get_by_event_id(
        self,
        event_id: str,
    ) -> Optional[dict[str, Any]]:
        """Return weather context associated with an event."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT *
                FROM {WEATHER_TABLE}
                WHERE event_id = ?
                """,
                (event_id,),
            )

            row = cursor.fetchone()

        if row is None:
            return None

        return dict(row)

    def get_all(self) -> pd.DataFrame:
        """Return all weather records."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {WEATHER_TABLE}
                ORDER BY weather_id
                """,
                connection,
            )

    def get_by_risk_category(
        self,
        category: str,
    ) -> pd.DataFrame:
        """Return records matching a weather-risk category."""

        with database_connection(
            self.database_path
        ) as connection:

            return pd.read_sql_query(
                f"""
                SELECT *
                FROM {WEATHER_TABLE}
                WHERE weather_risk_category = ?
                ORDER BY fire_weather_score DESC
                """,
                connection,
                params=(category,),
            )

    def get_high_risk(
        self,
        minimum_score: float = 0.7,
    ) -> pd.DataFrame:
        """Return weather records above a fire-weather score."""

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
                FROM {WEATHER_TABLE}
                WHERE fire_weather_score >= ?
                ORDER BY fire_weather_score DESC
                """,
                connection,
                params=(minimum_score,),
            )

    def count(self) -> int:
        """Return total number of weather records."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM {WEATHER_TABLE}
                """
            )

            row = cursor.fetchone()

        return int(row[0])

    def delete(
        self,
        weather_id: str,
    ) -> bool:
        """Delete a weather record by ID."""

        with database_connection(
            self.database_path
        ) as connection:

            cursor = connection.execute(
                f"""
                DELETE FROM {WEATHER_TABLE}
                WHERE weather_id = ?
                """,
                (weather_id,),
            )

            return cursor.rowcount > 0


__all__ = [
    "WEATHER_TABLE",
    "WEATHER_COLUMNS",
    "WeatherRepository",
]