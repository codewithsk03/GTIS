"""
THERMO-GUARD - Group 2 Context Intelligence
Industrial Context API Utilities

Provides API-facing retrieval, validation, statistics, data-quality
checks, and response builders for industrial context.

Underlying industrial calculations remain inside:
    industrial_context/

This module does not perform industrial-fire classification.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Core columns
# ---------------------------------------------------------------------

CORE_INDUSTRIAL_COLUMNS = [
    "event_id",
]


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_industrial_dataframe(
    industrial_df: pd.DataFrame,
    required_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Validate a Group 2 industrial-context DataFrame.
    """

    if not isinstance(industrial_df, pd.DataFrame):
        raise TypeError(
            "industrial_df must be a pandas DataFrame"
        )

    if "event_id" not in industrial_df.columns:
        raise ValueError(
            "Industrial output must contain 'event_id'"
        )

    if industrial_df.empty:
        raise ValueError(
            "Industrial DataFrame cannot be empty"
        )

    if industrial_df["event_id"].isna().any():
        raise ValueError(
            "event_id cannot contain missing values"
        )

    if not industrial_df["event_id"].is_unique:
        raise ValueError(
            "event_id must be unique in industrial output"
        )

    if required_columns is not None:
        missing = [
            column
            for column in required_columns
            if column not in industrial_df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required industrial columns: {missing}"
            )

    return industrial_df


# ---------------------------------------------------------------------
# Event retrieval
# ---------------------------------------------------------------------

def get_event_industrial_context(
    industrial_df: pd.DataFrame,
    event_id,
) -> pd.Series:
    """
    Retrieve industrial context for one event.
    """

    validate_industrial_dataframe(
        industrial_df
    )

    matches = industrial_df[
        industrial_df["event_id"] == event_id
    ]

    if matches.empty:
        raise KeyError(
            f"Event '{event_id}' was not found"
        )

    return matches.iloc[0]


def get_events_industrial_context(
    industrial_df: pd.DataFrame,
    event_ids: Iterable,
) -> pd.DataFrame:
    """
    Retrieve industrial context for multiple events.
    """

    validate_industrial_dataframe(
        industrial_df
    )

    event_ids = list(event_ids)

    if not event_ids:
        raise ValueError(
            "event_ids cannot be empty"
        )

    result = industrial_df[
        industrial_df["event_id"].isin(event_ids)
    ].copy()

    return result.reset_index(drop=True)


# ---------------------------------------------------------------------
# Numeric features
# ---------------------------------------------------------------------

def get_numeric_industrial_context(
    industrial_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Return numeric industrial features for one event.
    """

    event = get_event_industrial_context(
        industrial_df,
        event_id,
    )

    numeric_context = {}

    for column, value in event.items():

        if column == "event_id":
            continue

        if pd.api.types.is_numeric_dtype(
            industrial_df[column]
        ):
            if pd.isna(value):
                numeric_context[column] = None
            else:
                numeric_context[column] = float(value)

    return numeric_context


# ---------------------------------------------------------------------
# Industrial summary
# ---------------------------------------------------------------------

def summarize_industrial_context(
    industrial_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Produce a compact API-friendly industrial summary.
    """

    event = get_event_industrial_context(
        industrial_df,
        event_id,
    )

    summary = {
        "event_id": event_id,
        "feature_count": 0,
        "numeric_feature_count": 0,
        "missing_feature_count": 0,
        "industrial_features": {},
    }

    for column, value in event.items():

        if column == "event_id":
            continue

        summary["feature_count"] += 1

        if pd.isna(value):
            summary["missing_feature_count"] += 1
            summary["industrial_features"][column] = None

        elif isinstance(
            value,
            (bool, np.bool_),
        ):
            summary["industrial_features"][column] = bool(
                value
            )

        elif isinstance(
            value,
            (np.integer, int),
        ):
            summary["numeric_feature_count"] += 1
            summary["industrial_features"][column] = int(
                value
            )

        elif isinstance(
            value,
            (np.floating, float),
        ):
            summary["numeric_feature_count"] += 1
            summary["industrial_features"][column] = float(
                value
            )

        else:
            summary["industrial_features"][column] = value

    return summary


# ---------------------------------------------------------------------
# Industrial statistics
# ---------------------------------------------------------------------

def industrial_statistics(
    industrial_df: pd.DataFrame,
) -> dict:
    """
    Generate high-level industrial-context statistics.
    """

    validate_industrial_dataframe(
        industrial_df
    )

    numeric_columns = industrial_df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    statistics = {
        "event_count": int(
            industrial_df["event_id"].nunique()
        ),
        "feature_count": int(
            len(industrial_df.columns) - 1
        ),
        "numeric_feature_count": int(
            len(numeric_columns)
        ),
        "missing_value_count": int(
            industrial_df.drop(
                columns=["event_id"]
            ).isna().sum().sum()
        ),
        "columns": industrial_df.columns.tolist(),
    }

    # Common industrial-context indicators.
    indicator_columns = [
        "facility_distance_km",
        "facility_capacity",
        "facility_density",
        "industrial_score",
        "facility_match_score",
        "industrial_zone_score",
    ]

    for column in indicator_columns:

        if column not in industrial_df.columns:
            continue

        values = pd.to_numeric(
            industrial_df[column],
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

def industrial_data_quality(
    industrial_df: pd.DataFrame,
) -> dict:
    """
    Return industrial-data quality indicators.
    """

    validate_industrial_dataframe(
        industrial_df
    )

    feature_df = industrial_df.drop(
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
            industrial_df["event_id"].nunique()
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
# Industrial indicators
# ---------------------------------------------------------------------

def get_industrial_indicators(
    industrial_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Extract common industrial indicators when available.

    Missing indicators are returned as None instead of being inferred.
    """

    event = get_event_industrial_context(
        industrial_df,
        event_id,
    )

    indicator_columns = [
        "facility_distance_km",
        "facility_type",
        "facility_status",
        "facility_capacity",
        "facility_density",
        "facility_match_score",
        "industrial_score",
        "industrial_zone_score",
        "is_industrial",
        "facility_match",
    ]

    indicators = {
        "event_id": event_id
    }

    for column in indicator_columns:

        if column not in industrial_df.columns:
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

        else:
            indicators[column] = value

    return indicators


# ---------------------------------------------------------------------
# API response builders
# ---------------------------------------------------------------------

def build_industrial_context_response(
    industrial_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build single-event industrial-context response.
    """

    return {
        "success": True,
        "data": summarize_industrial_context(
            industrial_df,
            event_id,
        ),
    }


def build_industrial_batch_response(
    industrial_df: pd.DataFrame,
    event_ids: Iterable,
) -> dict:
    """
    Build batch industrial-context response.
    """

    result = get_events_industrial_context(
        industrial_df,
        event_ids,
    )

    return {
        "success": True,
        "count": int(len(result)),
        "data": result.to_dict(
            orient="records"
        ),
    }


def build_industrial_statistics_response(
    industrial_df: pd.DataFrame,
) -> dict:
    """
    Build industrial statistics response.
    """

    return {
        "success": True,
        "data": industrial_statistics(
            industrial_df
        ),
    }


def build_industrial_health_response(
    industrial_df: pd.DataFrame,
) -> dict:
    """
    Build industrial data-quality response.
    """

    return {
        "success": True,
        "data": industrial_data_quality(
            industrial_df
        ),
    }


def build_industrial_indicator_response(
    industrial_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build industrial-indicator response.
    """

    return {
        "success": True,
        "data": get_industrial_indicators(
            industrial_df,
            event_id,
        ),
    }


# ---------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------

__all__ = [
    "CORE_INDUSTRIAL_COLUMNS",
    "validate_industrial_dataframe",
    "get_event_industrial_context",
    "get_events_industrial_context",
    "get_numeric_industrial_context",
    "summarize_industrial_context",
    "industrial_statistics",
    "industrial_data_quality",
    "get_industrial_indicators",
    "build_industrial_context_response",
    "build_industrial_batch_response",
    "build_industrial_statistics_response",
    "build_industrial_health_response",
    "build_industrial_indicator_response",
]