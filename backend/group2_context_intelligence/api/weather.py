"""
THERMO-GUARD - Group 2 Context Intelligence
Weather Context API Utilities

Provides API-facing retrieval, validation, statistics, data-quality
checks, and response builders for weather/fire-weather intelligence.

Underlying calculations remain inside:
    weather_context/

This module does not independently calculate fire risk.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Core columns
# ---------------------------------------------------------------------

CORE_WEATHER_COLUMNS = [
    "event_id",
]


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_weather_dataframe(
    weather_df: pd.DataFrame,
    required_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Validate a Group 2 weather-context DataFrame.
    """

    if not isinstance(weather_df, pd.DataFrame):
        raise TypeError(
            "weather_df must be a pandas DataFrame"
        )

    if "event_id" not in weather_df.columns:
        raise ValueError(
            "Weather output must contain 'event_id'"
        )

    if weather_df.empty:
        raise ValueError(
            "Weather DataFrame cannot be empty"
        )

    if weather_df["event_id"].isna().any():
        raise ValueError(
            "event_id cannot contain missing values"
        )

    if not weather_df["event_id"].is_unique:
        raise ValueError(
            "event_id must be unique in weather output"
        )

    if required_columns is not None:
        missing = [
            column
            for column in required_columns
            if column not in weather_df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required weather columns: {missing}"
            )

    return weather_df


# ---------------------------------------------------------------------
# Event retrieval
# ---------------------------------------------------------------------

def get_event_weather_context(
    weather_df: pd.DataFrame,
    event_id,
) -> pd.Series:
    """
    Retrieve weather context for one event.
    """

    validate_weather_dataframe(
        weather_df
    )

    matches = weather_df[
        weather_df["event_id"] == event_id
    ]

    if matches.empty:
        raise KeyError(
            f"Event '{event_id}' was not found"
        )

    return matches.iloc[0]


def get_events_weather_context(
    weather_df: pd.DataFrame,
    event_ids: Iterable,
) -> pd.DataFrame:
    """
    Retrieve weather context for multiple events.
    """

    validate_weather_dataframe(
        weather_df
    )

    event_ids = list(event_ids)

    if not event_ids:
        raise ValueError(
            "event_ids cannot be empty"
        )

    result = weather_df[
        weather_df["event_id"].isin(event_ids)
    ].copy()

    return result.reset_index(drop=True)


# ---------------------------------------------------------------------
# Numeric features
# ---------------------------------------------------------------------

def get_numeric_weather_context(
    weather_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Return numeric weather features for one event.
    """

    event = get_event_weather_context(
        weather_df,
        event_id,
    )

    numeric_context = {}

    for column, value in event.items():

        if column == "event_id":
            continue

        if pd.api.types.is_numeric_dtype(
            weather_df[column]
        ):
            if pd.isna(value):
                numeric_context[column] = None
            else:
                numeric_context[column] = float(value)

    return numeric_context


# ---------------------------------------------------------------------
# Weather summary
# ---------------------------------------------------------------------

def summarize_weather_context(
    weather_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Produce a compact API-friendly weather summary.
    """

    event = get_event_weather_context(
        weather_df,
        event_id,
    )

    summary = {
        "event_id": event_id,
        "feature_count": 0,
        "numeric_feature_count": 0,
        "missing_feature_count": 0,
        "weather_features": {},
    }

    for column, value in event.items():

        if column == "event_id":
            continue

        summary["feature_count"] += 1

        if pd.isna(value):
            summary["missing_feature_count"] += 1
            summary["weather_features"][column] = None

        elif isinstance(
            value,
            (bool, np.bool_),
        ):
            summary["weather_features"][column] = bool(
                value
            )

        elif isinstance(
            value,
            (np.integer, int),
        ):
            summary["numeric_feature_count"] += 1
            summary["weather_features"][column] = int(
                value
            )

        elif isinstance(
            value,
            (np.floating, float),
        ):
            summary["numeric_feature_count"] += 1
            summary["weather_features"][column] = float(
                value
            )

        elif isinstance(
            value,
            pd.Timestamp,
        ):
            summary["weather_features"][column] = (
                value.isoformat()
            )

        else:
            summary["weather_features"][column] = value

    return summary


# ---------------------------------------------------------------------
# Weather statistics
# ---------------------------------------------------------------------

def weather_statistics(
    weather_df: pd.DataFrame,
) -> dict:
    """
    Generate high-level weather-context statistics.
    """

    validate_weather_dataframe(
        weather_df
    )

    numeric_columns = weather_df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    statistics = {
        "event_count": int(
            weather_df["event_id"].nunique()
        ),
        "feature_count": int(
            len(weather_df.columns) - 1
        ),
        "numeric_feature_count": int(
            len(numeric_columns)
        ),
        "missing_value_count": int(
            weather_df.drop(
                columns=["event_id"]
            ).isna().sum().sum()
        ),
        "columns": weather_df.columns.tolist(),
    }

    # Common weather/fire-weather indicators.
    indicator_columns = [
        "temperature_c",
        "temperature_anomaly_c",
        "temperature_percentile",
        "humidity_percent",
        "humidity_anomaly_percent",
        "dryness_signal",
        "precipitation_mm",
        "precipitation_anomaly_mm",
        "rainfall_deficit_signal",
        "wind_speed_ms",
        "wind_anomaly_ms",
        "wind_intensity_signal",
        "fire_weather_score",
    ]

    for column in indicator_columns:

        if column not in weather_df.columns:
            continue

        values = pd.to_numeric(
            weather_df[column],
            errors="coerce",
        )

        valid = values.dropna()

        if valid.empty:
            continue

        statistics[f"{column}_mean"] = float(
            valid.mean()
        )

        statistics[f"{column}_max"] = float(
            valid.max()
        )

        statistics[f"{column}_min"] = float(
            valid.min()
        )

    return statistics


# ---------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------

def weather_data_quality(
    weather_df: pd.DataFrame,
) -> dict:
    """
    Return weather-data quality indicators.
    """

    validate_weather_dataframe(
        weather_df
    )

    feature_df = weather_df.drop(
        columns=["event_id"]
    )

    total_cells = feature_df.size

    missing_cells = int(
        feature_df.isna().sum().sum()
    )

    if total_cells == 0:
        completeness = 1.0
    else:
        completeness = (
            1.0
            - missing_cells / total_cells
        )

    return {
        "event_count": int(
            weather_df["event_id"].nunique()
        ),
        "feature_count": int(
            feature_df.shape[1]
        ),
        "missing_cells": missing_cells,
        "total_cells": int(total_cells),
        "completeness_ratio": float(
            np.clip(
                completeness,
                0.0,
                1.0,
            )
        ),
        "status": (
            "healthy"
            if completeness >= 0.95
            else "warning"
            if completeness >= 0.80
            else "degraded"
        ),
    }


# ---------------------------------------------------------------------
# Fire-weather indicators
# ---------------------------------------------------------------------

def get_fire_weather_indicators(
    weather_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Extract common fire-weather indicators when available.

    Missing indicators are returned as None instead of being inferred.
    """

    event = get_event_weather_context(
        weather_df,
        event_id,
    )

    indicator_columns = [
        "temperature_c",
        "temperature_anomaly_c",
        "temperature_percentile",
        "humidity_percent",
        "humidity_anomaly_percent",
        "dryness_signal",
        "precipitation_mm",
        "precipitation_anomaly_mm",
        "rainfall_deficit_signal",
        "wind_speed_ms",
        "wind_direction_deg",
        "wind_anomaly_ms",
        "wind_intensity_signal",
        "wind_spread_signal",
        "fire_weather_score",
        "fire_weather_risk",
    ]

    indicators = {
        "event_id": event_id
    }

    for column in indicator_columns:

        if column not in weather_df.columns:
            indicators[column] = None
            continue

        value = event[column]

        if pd.isna(value):
            indicators[column] = None

        elif isinstance(
            value,
            (bool, np.bool_),
        ):
            indicators[column] = bool(value)

        elif isinstance(
            value,
            (np.integer, int),
        ):
            indicators[column] = int(value)

        elif isinstance(
            value,
            (np.floating, float),
        ):
            indicators[column] = float(value)

        elif isinstance(
            value,
            pd.Timestamp,
        ):
            indicators[column] = value.isoformat()

        else:
            indicators[column] = value

    return indicators


# ---------------------------------------------------------------------
# Weather component extraction
# ---------------------------------------------------------------------

def get_weather_components(
    weather_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Extract temperature, humidity, precipitation, and wind components
    for one event when those fields are available.
    """

    event = get_event_weather_context(
        weather_df,
        event_id,
    )

    component_groups = {
        "temperature": [
            "temperature_c",
            "temperature_anomaly_c",
            "temperature_percentile",
            "heat_signal",
            "temperature_risk",
        ],
        "humidity": [
            "humidity_percent",
            "humidity_anomaly_percent",
            "dryness_signal",
            "humidity_percentile",
            "combined_dryness",
            "humidity_risk",
        ],
        "precipitation": [
            "precipitation_mm",
            "precipitation_anomaly_mm",
            "rainfall_signal",
            "rainfall_deficit_signal",
            "recent_rainfall_mm",
            "recent_rainfall_signal",
            "precipitation_risk",
        ],
        "wind": [
            "wind_speed_ms",
            "wind_direction_deg",
            "wind_anomaly_ms",
            "wind_intensity_signal",
            "wind_spread_signal",
            "direction_difference_deg",
            "direction_consistency",
            "wind_risk",
        ],
    }

    components = {
        "event_id": event_id
    }

    for component, columns in component_groups.items():

        components[component] = {}

        for column in columns:

            if column not in weather_df.columns:
                continue

            value = event[column]

            if pd.isna(value):
                components[component][column] = None

            elif isinstance(
                value,
                (bool, np.bool_),
            ):
                components[component][column] = bool(
                    value
                )

            elif isinstance(
                value,
                (np.integer, int),
            ):
                components[component][column] = int(
                    value
                )

            elif isinstance(
                value,
                (np.floating, float),
            ):
                components[component][column] = float(
                    value
                )

            elif isinstance(
                value,
                pd.Timestamp,
            ):
                components[component][column] = (
                    value.isoformat()
                )

            else:
                components[component][column] = value

    return components


# ---------------------------------------------------------------------
# API response builders
# ---------------------------------------------------------------------

def build_weather_context_response(
    weather_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build single-event weather response.
    """

    return {
        "success": True,
        "data": summarize_weather_context(
            weather_df,
            event_id,
        ),
    }


def build_weather_batch_response(
    weather_df: pd.DataFrame,
    event_ids: Iterable,
) -> dict:
    """
    Build batch weather response.
    """

    result = get_events_weather_context(
        weather_df,
        event_ids,
    )

    return {
        "success": True,
        "count": int(len(result)),
        "data": result.to_dict(
            orient="records"
        ),
    }


def build_weather_statistics_response(
    weather_df: pd.DataFrame,
) -> dict:
    """
    Build weather statistics response.
    """

    return {
        "success": True,
        "data": weather_statistics(
            weather_df
        ),
    }


def build_weather_health_response(
    weather_df: pd.DataFrame,
) -> dict:
    """
    Build weather data-quality response.
    """

    return {
        "success": True,
        "data": weather_data_quality(
            weather_df
        ),
    }


def build_fire_weather_indicator_response(
    weather_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build fire-weather indicator response.
    """

    return {
        "success": True,
        "data": get_fire_weather_indicators(
            weather_df,
            event_id,
        ),
    }


def build_weather_components_response(
    weather_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build weather-component response.
    """

    return {
        "success": True,
        "data": get_weather_components(
            weather_df,
            event_id,
        ),
    }


# ---------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------

__all__ = [
    "CORE_WEATHER_COLUMNS",
    "validate_weather_dataframe",
    "get_event_weather_context",
    "get_events_weather_context",
    "get_numeric_weather_context",
    "summarize_weather_context",
    "weather_statistics",
    "weather_data_quality",
    "get_fire_weather_indicators",
    "get_weather_components",
    "build_weather_context_response",
    "build_weather_batch_response",
    "build_weather_statistics_response",
    "build_weather_health_response",
    "build_fire_weather_indicator_response",
    "build_weather_components_response",
]