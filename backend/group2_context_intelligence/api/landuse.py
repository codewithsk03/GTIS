"""
THERMO-GUARD - Group 2 Context Intelligence
Land-Use Context API Utilities

Provides API-facing retrieval, validation, statistics, data-quality
checks, and response builders for land-use intelligence.

Underlying land-use calculations remain inside:
    land_use/

This module does not perform source classification.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Core columns
# ---------------------------------------------------------------------

CORE_LANDUSE_COLUMNS = [
    "event_id",
]


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_landuse_dataframe(
    landuse_df: pd.DataFrame,
    required_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Validate a Group 2 land-use context DataFrame.
    """

    if not isinstance(landuse_df, pd.DataFrame):
        raise TypeError(
            "landuse_df must be a pandas DataFrame"
        )

    if "event_id" not in landuse_df.columns:
        raise ValueError(
            "Land-use output must contain 'event_id'"
        )

    if landuse_df.empty:
        raise ValueError(
            "Land-use DataFrame cannot be empty"
        )

    if landuse_df["event_id"].isna().any():
        raise ValueError(
            "event_id cannot contain missing values"
        )

    if not landuse_df["event_id"].is_unique:
        raise ValueError(
            "event_id must be unique in land-use output"
        )

    if required_columns is not None:
        missing = [
            column
            for column in required_columns
            if column not in landuse_df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required land-use columns: {missing}"
            )

    return landuse_df


# ---------------------------------------------------------------------
# Event retrieval
# ---------------------------------------------------------------------

def get_event_landuse_context(
    landuse_df: pd.DataFrame,
    event_id,
) -> pd.Series:
    """
    Retrieve land-use context for one event.
    """

    validate_landuse_dataframe(
        landuse_df
    )

    matches = landuse_df[
        landuse_df["event_id"] == event_id
    ]

    if matches.empty:
        raise KeyError(
            f"Event '{event_id}' was not found"
        )

    return matches.iloc[0]


def get_events_landuse_context(
    landuse_df: pd.DataFrame,
    event_ids: Iterable,
) -> pd.DataFrame:
    """
    Retrieve land-use context for multiple events.
    """

    validate_landuse_dataframe(
        landuse_df
    )

    event_ids = list(event_ids)

    if not event_ids:
        raise ValueError(
            "event_ids cannot be empty"
        )

    result = landuse_df[
        landuse_df["event_id"].isin(event_ids)
    ].copy()

    return result.reset_index(drop=True)


# ---------------------------------------------------------------------
# Numeric features
# ---------------------------------------------------------------------

def get_numeric_landuse_context(
    landuse_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Return numeric land-use features for one event.
    """

    event = get_event_landuse_context(
        landuse_df,
        event_id,
    )

    numeric_context = {}

    for column, value in event.items():

        if column == "event_id":
            continue

        if pd.api.types.is_numeric_dtype(
            landuse_df[column]
        ):
            if pd.isna(value):
                numeric_context[column] = None
            else:
                numeric_context[column] = float(value)

    return numeric_context


# ---------------------------------------------------------------------
# Land-use summary
# ---------------------------------------------------------------------

def summarize_landuse_context(
    landuse_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Produce a compact API-friendly land-use summary.
    """

    event = get_event_landuse_context(
        landuse_df,
        event_id,
    )

    summary = {
        "event_id": event_id,
        "feature_count": 0,
        "numeric_feature_count": 0,
        "missing_feature_count": 0,
        "landuse_features": {},
    }

    for column, value in event.items():

        if column == "event_id":
            continue

        summary["feature_count"] += 1

        if pd.isna(value):
            summary["missing_feature_count"] += 1
            summary["landuse_features"][column] = None

        elif isinstance(
            value,
            (bool, np.bool_),
        ):
            summary["landuse_features"][column] = bool(
                value
            )

        elif isinstance(
            value,
            (np.integer, int),
        ):
            summary["numeric_feature_count"] += 1
            summary["landuse_features"][column] = int(
                value
            )

        elif isinstance(
            value,
            (np.floating, float),
        ):
            summary["numeric_feature_count"] += 1
            summary["landuse_features"][column] = float(
                value
            )

        else:
            summary["landuse_features"][column] = value

    return summary


# ---------------------------------------------------------------------
# Land-use statistics
# ---------------------------------------------------------------------

def landuse_statistics(
    landuse_df: pd.DataFrame,
) -> dict:
    """
    Generate high-level land-use statistics.
    """

    validate_landuse_dataframe(
        landuse_df
    )

    numeric_columns = landuse_df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    statistics = {
        "event_count": int(
            landuse_df["event_id"].nunique()
        ),
        "feature_count": int(
            len(landuse_df.columns) - 1
        ),
        "numeric_feature_count": int(
            len(numeric_columns)
        ),
        "missing_value_count": int(
            landuse_df.drop(
                columns=["event_id"]
            ).isna().sum().sum()
        ),
        "columns": landuse_df.columns.tolist(),
    }

    # Common land-use indicators.
    indicator_columns = [
        "agricultural_fraction",
        "forest_fraction",
        "vegetation_fraction",
        "industrial_fraction",
        "mining_fraction",
        "urban_fraction",
        "residential_fraction",
        "commercial_fraction",
        "bare_land_fraction",
        "water_fraction",
        "thermal_landuse_correlation",
        "landuse_correlation_score",
    ]

    for column in indicator_columns:

        if column not in landuse_df.columns:
            continue

        values = pd.to_numeric(
            landuse_df[column],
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

def landuse_data_quality(
    landuse_df: pd.DataFrame,
) -> dict:
    """
    Return land-use data-quality indicators.
    """

    validate_landuse_dataframe(
        landuse_df
    )

    feature_df = landuse_df.drop(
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
            landuse_df["event_id"].nunique()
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
# Land-use indicators
# ---------------------------------------------------------------------

def get_landuse_indicators(
    landuse_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Extract common land-use indicators when available.

    Missing indicators are returned as None instead of being inferred.
    """

    event = get_event_landuse_context(
        landuse_df,
        event_id,
    )

    indicator_columns = [
        "agricultural_fraction",
        "forest_fraction",
        "vegetation_fraction",
        "industrial_fraction",
        "mining_fraction",
        "urban_fraction",
        "residential_fraction",
        "commercial_fraction",
        "bare_land_fraction",
        "water_fraction",
        "thermal_landuse_correlation",
        "landuse_correlation_score",
        "dominant_landuse",
    ]

    indicators = {
        "event_id": event_id
    }

    for column in indicator_columns:

        if column not in landuse_df.columns:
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
# Land-use composition
# ---------------------------------------------------------------------

def get_landuse_composition(
    landuse_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Extract available land-use fractions for one event.

    Fractions are returned only when present in the DataFrame.
    """

    event = get_event_landuse_context(
        landuse_df,
        event_id,
    )

    fraction_keywords = (
        "fraction",
        "share",
        "proportion",
    )

    composition = {
        "event_id": event_id,
        "landuse_fractions": {},
    }

    for column, value in event.items():

        if column == "event_id":
            continue

        column_lower = str(column).lower()

        if not any(
            keyword in column_lower
            for keyword in fraction_keywords
        ):
            continue

        if pd.isna(value):
            composition[
                "landuse_fractions"
            ][column] = None
        else:
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue

            composition[
                "landuse_fractions"
            ][column] = float(
                np.clip(
                    numeric_value,
                    0.0,
                    1.0,
                )
            )

    return composition


# ---------------------------------------------------------------------
# API response builders
# ---------------------------------------------------------------------

def build_landuse_context_response(
    landuse_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build single-event land-use response.
    """

    return {
        "success": True,
        "data": summarize_landuse_context(
            landuse_df,
            event_id,
        ),
    }


def build_landuse_batch_response(
    landuse_df: pd.DataFrame,
    event_ids: Iterable,
) -> dict:
    """
    Build batch land-use response.
    """

    result = get_events_landuse_context(
        landuse_df,
        event_ids,
    )

    return {
        "success": True,
        "count": int(len(result)),
        "data": result.to_dict(
            orient="records"
        ),
    }


def build_landuse_statistics_response(
    landuse_df: pd.DataFrame,
) -> dict:
    """
    Build land-use statistics response.
    """

    return {
        "success": True,
        "data": landuse_statistics(
            landuse_df
        ),
    }


def build_landuse_health_response(
    landuse_df: pd.DataFrame,
) -> dict:
    """
    Build land-use data-quality response.
    """

    return {
        "success": True,
        "data": landuse_data_quality(
            landuse_df
        ),
    }


def build_landuse_indicator_response(
    landuse_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build land-use indicator response.
    """

    return {
        "success": True,
        "data": get_landuse_indicators(
            landuse_df,
            event_id,
        ),
    }


def build_landuse_composition_response(
    landuse_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build land-use composition response.
    """

    return {
        "success": True,
        "data": get_landuse_composition(
            landuse_df,
            event_id,
        ),
    }


# ---------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------

__all__ = [
    "CORE_LANDUSE_COLUMNS",
    "validate_landuse_dataframe",
    "get_event_landuse_context",
    "get_events_landuse_context",
    "get_numeric_landuse_context",
    "summarize_landuse_context",
    "landuse_statistics",
    "landuse_data_quality",
    "get_landuse_indicators",
    "get_landuse_composition",
    "build_landuse_context_response",
    "build_landuse_batch_response",
    "build_landuse_statistics_response",
    "build_landuse_health_response",
    "build_landuse_indicator_response",
    "build_landuse_composition_response",
]