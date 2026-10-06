"""
ERA5-Land data loader for Group 2.

Responsibilities:
- Load ERA5 / ERA5-Land data from CSV or Parquet.
- Validate required meteorological columns.
- Normalize timestamps.
- Validate latitude/longitude.
- Match weather observations to thermal events.
- Keep the loader independent from the external CDS API.

The module does not download data automatically.
External data acquisition can be connected later through the pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


DEFAULT_REQUIRED_COLUMNS = [
    "timestamp",
    "latitude",
    "longitude",
]

WEATHER_COLUMNS = [
    "temperature_c",
    "relative_humidity",
    "precipitation_mm",
    "wind_speed_mps",
    "wind_direction_deg",
    "surface_pressure_hpa",
    "soil_moisture",
]


def validate_weather_dataframe(
    data: pd.DataFrame,
    required_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Validate an ERA5/ERA5-Land weather DataFrame.

    Returns a cleaned copy without changing the original DataFrame.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    required = list(
        required_columns
        if required_columns is not None
        else DEFAULT_REQUIRED_COLUMNS
    )

    missing = [
        column
        for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required weather columns: {missing}"
        )

    result = data.copy()

    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        errors="coerce",
        utc=True,
    )

    if result["timestamp"].isna().any():
        raise ValueError(
            "Weather data contains invalid timestamps."
        )

    result["latitude"] = pd.to_numeric(
        result["latitude"],
        errors="coerce",
    )

    result["longitude"] = pd.to_numeric(
        result["longitude"],
        errors="coerce",
    )

    if result["latitude"].isna().any():
        raise ValueError(
            "Weather data contains invalid latitude values."
        )

    if result["longitude"].isna().any():
        raise ValueError(
            "Weather data contains invalid longitude values."
        )

    if (
        (result["latitude"] < -90)
        | (result["latitude"] > 90)
    ).any():
        raise ValueError(
            "Latitude must be between -90 and 90."
        )

    if (
        (result["longitude"] < -180)
        | (result["longitude"] > 180)
    ).any():
        raise ValueError(
            "Longitude must be between -180 and 180."
        )

    numeric_columns = [
        column
        for column in WEATHER_COLUMNS
        if column in result.columns
    ]

    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    result = result.sort_values(
        ["timestamp", "latitude", "longitude"]
    ).reset_index(drop=True)

    return result


def load_weather_csv(
    file_path: str | Path,
    required_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Load and validate weather data from CSV."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Weather file not found: {path}"
        )

    if path.suffix.lower() != ".csv":
        raise ValueError(
            "load_weather_csv expects a CSV file."
        )

    data = pd.read_csv(path)

    return validate_weather_dataframe(
        data,
        required_columns=required_columns,
    )


def load_weather_parquet(
    file_path: str | Path,
    required_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Load and validate weather data from Parquet."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Weather file not found: {path}"
        )

    if path.suffix.lower() not in {
        ".parquet",
        ".pq",
    }:
        raise ValueError(
            "load_weather_parquet expects a Parquet file."
        )

    data = pd.read_parquet(path)

    return validate_weather_dataframe(
        data,
        required_columns=required_columns,
    )


def load_weather(
    file_path: str | Path,
    required_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Automatically select a weather loader based on file extension.
    """

    path = Path(file_path)

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return load_weather_csv(
            path,
            required_columns=required_columns,
        )

    if suffix in {".parquet", ".pq"}:
        return load_weather_parquet(
            path,
            required_columns=required_columns,
        )

    raise ValueError(
        f"Unsupported weather file format: {suffix}"
    )


def normalize_weather_columns(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize common ERA5/ERA5-Land variable names.

    Existing canonical names are preserved.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    result = data.copy()

    aliases = {
        "time": "timestamp",
        "datetime": "timestamp",
        "date_time": "timestamp",
        "lat": "latitude",
        "lon": "longitude",
        "temperature": "temperature_c",
        "temperature_2m": "temperature_c",
        "t2m": "temperature_c",
        "relative_humidity_2m": "relative_humidity",
        "rh": "relative_humidity",
        "total_precipitation": "precipitation_mm",
        "tp": "precipitation_mm",
        "wind_speed": "wind_speed_mps",
        "surface_pressure": "surface_pressure_hpa",
        "sp": "surface_pressure_hpa",
        "soil_moisture_layer_1": "soil_moisture",
    }

    rename_map = {}

    for source, target in aliases.items():

        if (
            source in result.columns
            and target not in result.columns
        ):
            rename_map[source] = target

    if rename_map:
        result = result.rename(
            columns=rename_map
        )

    return result


def prepare_weather_data(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize and validate raw weather data.
    """

    normalized = normalize_weather_columns(
        data
    )

    return validate_weather_dataframe(
        normalized
    )


def filter_time_window(
    data: pd.DataFrame,
    start_time: object,
    end_time: object,
) -> pd.DataFrame:
    """Return weather observations inside a time window."""

    validated = validate_weather_dataframe(
        data
    )

    

    start = pd.Timestamp(start_time)

    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")

    end = pd.Timestamp(end_time)

    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    else:
        end = end.tz_convert("UTC")

    if end < start:
        raise ValueError(
            "end_time must be greater than or equal to start_time."
        )

    mask = (
        (validated["timestamp"] >= start)
        & (validated["timestamp"] <= end)
    )

    return validated.loc[
        mask
    ].reset_index(drop=True)


def nearest_weather_observation(
    event_latitude: float,
    event_longitude: float,
    event_time: object,
    weather_data: pd.DataFrame,
    max_time_difference_hours: float = 3.0,
) -> Optional[pd.Series]:
    """
    Find the nearest weather observation to an event.

    Distance is calculated using a local equirectangular
    approximation. Time and spatial distance are combined
    into a deterministic nearest-observation score.
    """

    if max_time_difference_hours < 0:
        raise ValueError(
            "max_time_difference_hours cannot be negative."
        )

    weather = validate_weather_dataframe(
        weather_data
    )

    if weather.empty:
        return None

    event_latitude = float(
        event_latitude
    )

    event_longitude = float(
        event_longitude
    )

    if not -90 <= event_latitude <= 90:
        raise ValueError(
            "event_latitude must be between -90 and 90."
        )

    if not -180 <= event_longitude <= 180:
        raise ValueError(
            "event_longitude must be between -180 and 180."
        )

    

    event_timestamp = pd.Timestamp(event_time)

    if event_timestamp.tzinfo is None:
        event_timestamp = event_timestamp.tz_localize("UTC")
    else:
        event_timestamp = event_timestamp.tz_convert("UTC")

    time_difference_hours = (
        (
            weather["timestamp"]
            - event_timestamp
        ).abs()
        / pd.Timedelta(hours=1)
    )

    temporal_mask = (
        time_difference_hours
        <= max_time_difference_hours
    )

    candidates = weather.loc[
        temporal_mask
    ].copy()

    if candidates.empty:
        return None

    lat_rad = np.radians(
        event_latitude
    )

    lat_diff = np.radians(
        candidates["latitude"]
        - event_latitude
    )

    lon_diff = np.radians(
        candidates["longitude"]
        - event_longitude
    )

    x = (
        lon_diff
        * np.cos(lat_rad)
    )

    y = lat_diff

    earth_radius_km = 6371.0088

    candidates["_distance_km"] = (
        np.sqrt(
            x * x
            + y * y
        )
        * earth_radius_km
    )

    candidates["_time_difference_hours"] = (
        time_difference_hours.loc[
            candidates.index
        ]
    )

    # Combined normalized score:
    # spatial distance + temporal distance
    candidates["_match_score"] = (
        candidates["_distance_km"]
        + (
            candidates["_time_difference_hours"]
            * 10.0
        )
    )

    best_index = candidates[
        "_match_score"
    ].idxmin()

    result = candidates.loc[
        best_index
    ].copy()

    result = result.drop(
        labels=[
            "_distance_km",
            "_time_difference_hours",
            "_match_score",
        ]
    )

    return result


def attach_nearest_weather(
    events: pd.DataFrame,
    weather_data: pd.DataFrame,
    event_latitude_column: str = "latitude",
    event_longitude_column: str = "longitude",
    event_time_column: str = "start_time",
    max_time_difference_hours: float = 3.0,
) -> pd.DataFrame:
    """
    Attach nearest weather observations to thermal events.
    """

    if not isinstance(
        events,
        pd.DataFrame,
    ):
        raise TypeError(
            "events must be a pandas DataFrame."
        )

    required_event_columns = {
        event_latitude_column,
        event_longitude_column,
        event_time_column,
    }

    missing = (
        required_event_columns
        - set(events.columns)
    )

    if missing:
        raise ValueError(
            f"Missing event columns: {sorted(missing)}"
        )

    weather = validate_weather_dataframe(
        weather_data
    )

    result = events.copy()

    weather_value_columns = [
        column
        for column in WEATHER_COLUMNS
        if column in weather.columns
    ]

    output_columns = [
        f"weather_{column}"
        for column in weather_value_columns
    ]

    for column in output_columns:
        result[column] = np.nan

    result["weather_observation_time"] = pd.Series(
        pd.NaT,
        index=result.index,
        dtype="datetime64[ns, UTC]",
   )
    result["weather_distance_km"] = np.nan
    result["weather_time_difference_hours"] = np.nan

    for index, event in result.iterrows():

        if (
            pd.isna(
                event[event_latitude_column]
            )
            or pd.isna(
                event[event_longitude_column]
            )
            or pd.isna(
                event[event_time_column]
            )
        ):
            continue

        matched = nearest_weather_observation(
            event_latitude=float(
                event[event_latitude_column]
            ),
            event_longitude=float(
                event[event_longitude_column]
            ),
            event_time=event[
                event_time_column
            ],
            weather_data=weather,
            max_time_difference_hours=max_time_difference_hours,
        )

        if matched is None:
            continue

        for column in weather_value_columns:

            result.loc[
                index,
                f"weather_{column}",
            ] = matched[column]

        matched_timestamp = pd.Timestamp(
            matched["timestamp"]
        )

        if matched_timestamp.tzinfo is None:
            matched_timestamp = matched_timestamp.tz_localize("UTC")
        else:
            matched_timestamp = matched_timestamp.tz_convert("UTC")

        result.loc[
            index,
            "weather_observation_time",
            ] = matched_timestamp

        lat_rad = np.radians(
            float(event[event_latitude_column])
        )

        lat_diff = np.radians(
            float(matched["latitude"])
            - float(event[event_latitude_column])
        )

        lon_diff = np.radians(
            float(matched["longitude"])
            - float(event[event_longitude_column])
        )

        x = (
            lon_diff
            * np.cos(lat_rad)
        )

        y = lat_diff

        result.loc[
            index,
            "weather_distance_km",
        ] = (
            np.sqrt(
                x * x
                + y * y
            )
            * 6371.0088
        )

        result.loc[
            index,
            "weather_time_difference_hours",
        ] = abs(
            (
                pd.Timestamp(
                    matched["timestamp"]
                )
                - pd.Timestamp(
                    event[event_time_column]
                )
            ).total_seconds()
            / 3600.0
        )

    return result


__all__ = [
    "DEFAULT_REQUIRED_COLUMNS",
    "WEATHER_COLUMNS",
    "validate_weather_dataframe",
    "load_weather_csv",
    "load_weather_parquet",
    "load_weather",
    "normalize_weather_columns",
    "prepare_weather_data",
    "filter_time_window",
    "nearest_weather_observation",
    "attach_nearest_weather",
]