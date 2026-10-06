"""
THERMO-GUARD - Group 2 Context Intelligence
Flare Intelligence API Utilities

Provides API-facing retrieval, validation, statistics, and response
builders for flare-related context.

Underlying flare calculations remain inside:
    flare_intelligence/

This module does not independently classify a thermal event.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Core columns
# ---------------------------------------------------------------------

CORE_FLARE_COLUMNS = [
    "event_id",
]


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_flare_dataframe(
    flare_df: pd.DataFrame,
    required_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Validate a Group 2 flare-intelligence DataFrame.
    """

    if not isinstance(flare_df, pd.DataFrame):
        raise TypeError(
            "flare_df must be a pandas DataFrame"
        )

    if "event_id" not in flare_df.columns:
        raise ValueError(
            "Flare output must contain 'event_id'"
        )

    if flare_df.empty:
        raise ValueError(
            "Flare DataFrame cannot be empty"
        )

    if flare_df["event_id"].isna().any():
        raise ValueError(
            "event_id cannot contain missing values"
        )

    if not flare_df["event_id"].is_unique:
        raise ValueError(
            "event_id must be unique in flare output"
        )

    if required_columns is not None:
        missing = [
            column
            for column in required_columns
            if column not in flare_df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required flare columns: {missing}"
            )

    return flare_df


# ---------------------------------------------------------------------
# Event retrieval
# ---------------------------------------------------------------------

def get_event_flare_context(
    flare_df: pd.DataFrame,
    event_id,
) -> pd.Series:
    """
    Retrieve flare context for one event.
    """

    validate_flare_dataframe(flare_df)

    matches = flare_df[
        flare_df["event_id"] == event_id
    ]

    if matches.empty:
        raise KeyError(
            f"Event '{event_id}' was not found"
        )

    return matches.iloc[0]


def get_events_flare_context(
    flare_df: pd.DataFrame,
    event_ids: Iterable,
) -> pd.DataFrame:
    """
    Retrieve flare context for multiple events.
    """

    validate_flare_dataframe(flare_df)

    event_ids = list(event_ids)

    if not event_ids:
        raise ValueError(
            "event_ids cannot be empty"
        )

    result = flare_df[
        flare_df["event_id"].isin(event_ids)
    ].copy()

    return result.reset_index(drop=True)


# ---------------------------------------------------------------------
# Numeric features
# ---------------------------------------------------------------------

def get_numeric_flare_context(
    flare_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Return numeric flare features for one event.
    """

    event = get_event_flare_context(
        flare_df,
        event_id,
    )

    numeric_context = {}

    for column, value in event.items():

        if column == "event_id":
            continue

        if pd.api.types.is_numeric_dtype(
            flare_df[column]
        ):
            if pd.isna(value):
                numeric_context[column] = None
            else:
                numeric_context[column] = float(value)

    return numeric_context


# ---------------------------------------------------------------------
# Flare summary
# ---------------------------------------------------------------------

def summarize_flare_context(
    flare_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Produce a compact API-friendly flare summary.
    """

    event = get_event_flare_context(
        flare_df,
        event_id,
    )

    summary = {
        "event_id": event_id,
        "feature_count": 0,
        "numeric_feature_count": 0,
        "missing_feature_count": 0,
        "flare_features": {},
    }

    for column, value in event.items():

        if column == "event_id":
            continue

        summary["feature_count"] += 1

        if pd.isna(value):
            summary["missing_feature_count"] += 1
            summary["flare_features"][column] = None

        elif isinstance(
            value,
            (bool, np.bool_),
        ):
            summary["flare_features"][column] = bool(value)

        elif isinstance(
            value,
            (np.integer, int),
        ):
            summary["numeric_feature_count"] += 1
            summary["flare_features"][column] = int(value)

        elif isinstance(
            value,
            (np.floating, float),
        ):
            summary["numeric_feature_count"] += 1
            summary["flare_features"][column] = float(value)

        else:
            summary["flare_features"][column] = value

    return summary


# ---------------------------------------------------------------------
# Flare statistics
# ---------------------------------------------------------------------

def flare_statistics(
    flare_df: pd.DataFrame,
) -> dict:
    """
    Generate high-level statistics for flare intelligence.
    """

    validate_flare_dataframe(flare_df)

    numeric_columns = flare_df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    statistics = {
        "event_count": int(
            flare_df["event_id"].nunique()
        ),
        "feature_count": int(
            len(flare_df.columns) - 1
        ),
        "numeric_feature_count": int(
            len(numeric_columns)
        ),
        "missing_value_count": int(
            flare_df.drop(
                columns=["event_id"]
            ).isna().sum().sum()
        ),
        "columns": flare_df.columns.tolist(),
    }

    # Common flare-related indicators.
    for column in [
        "flare_score",
        "routine_flare_score",
        "flare_anomaly_score",
        "fire_flare_score",
        "flare_distance_km",
    ]:
        if column in flare_df.columns:
            values = pd.to_numeric(
                flare_df[column],
                errors="coerce",
            )

            valid = values.dropna()

            if not valid.empty:
                statistics[f"{column}_mean"] = float(
                    valid.mean()
                )
                statistics[f"{column}_max"] = float(
                    valid.max()
                )

    return statistics


# ---------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------

def flare_data_quality(
    flare_df: pd.DataFrame,
) -> dict:
    """
    Return flare-data quality indicators.
    """

    validate_flare_dataframe(flare_df)

    feature_df = flare_df.drop(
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
            flare_df["event_id"].nunique()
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
# Classification indicator extraction
# ---------------------------------------------------------------------

def get_flare_indicators(
    flare_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Extract common flare-vs-fire indicators when available.

    Missing indicators are returned as None rather than invented.
    """

    event = get_event_flare_context(
        flare_df,
        event_id,
    )

    indicator_columns = [
        "flare_score",
        "routine_flare_score",
        "flare_anomaly_score",
        "fire_flare_score",
        "flare_distance_km",
        "is_routine_flare",
        "is_flare",
        "flare_match",
    ]

    indicators = {
        "event_id": event_id
    }

    for column in indicator_columns:

        if column not in flare_df.columns:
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

def build_flare_context_response(
    flare_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build single-event flare-context response.
    """

    return {
        "success": True,
        "data": summarize_flare_context(
            flare_df,
            event_id,
        ),
    }


def build_flare_batch_response(
    flare_df: pd.DataFrame,
    event_ids: Iterable,
) -> dict:
    """
    Build batch flare-context response.
    """

    result = get_events_flare_context(
        flare_df,
        event_ids,
    )

    return {
        "success": True,
        "count": int(len(result)),
        "data": result.to_dict(
            orient="records"
        ),
    }


def build_flare_statistics_response(
    flare_df: pd.DataFrame,
) -> dict:
    """
    Build flare statistics response.
    """

    return {
        "success": True,
        "data": flare_statistics(
            flare_df
        ),
    }


def build_flare_health_response(
    flare_df: pd.DataFrame,
) -> dict:
    """
    Build flare data-quality response.
    """

    return {
        "success": True,
        "data": flare_data_quality(
            flare_df
        ),
    }


def build_flare_indicator_response(
    flare_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build flare-indicator response.
    """

    return {
        "success": True,
        "data": get_flare_indicators(
            flare_df,
            event_id,
        ),
    }


# ---------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------

__all__ = [
    "CORE_FLARE_COLUMNS",
    "validate_flare_dataframe",
    "get_event_flare_context",
    "get_events_flare_context",
    "get_numeric_flare_context",
    "summarize_flare_context",
    "flare_statistics",
    "flare_data_quality",
    "get_flare_indicators",
    "build_flare_context_response",
    "build_flare_batch_response",
    "build_flare_statistics_response",
    "build_flare_health_response",
    "build_flare_indicator_response",
]