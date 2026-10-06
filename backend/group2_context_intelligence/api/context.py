"""
THERMO-GUARD - Group 2 Context Intelligence
Context API Utilities

This module provides a lightweight API-facing interface for retrieving,
validating, and summarizing Group 2 context intelligence.

The actual context calculations remain inside:
    geospatial/
    industrial_context/
    flare_intelligence/
    land_use/
    weather_context/
    wildfire_context/
    feature_engineering/

This module does not perform classification itself.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Required Group 2 output columns
# ---------------------------------------------------------------------

CORE_CONTEXT_COLUMNS = [
    "event_id",
]


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_context_dataframe(
    context_df: pd.DataFrame,
    required_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Validate a Group 2 context DataFrame.

    Parameters
    ----------
    context_df:
        Group 2 context feature DataFrame.

    required_columns:
        Optional additional columns required by the caller.

    Returns
    -------
    pd.DataFrame
        Validated input DataFrame.
    """

    if not isinstance(context_df, pd.DataFrame):
        raise TypeError(
            "context_df must be a pandas DataFrame"
        )

    if "event_id" not in context_df.columns:
        raise ValueError(
            "Group 2 context output must contain 'event_id'"
        )

    if context_df.empty:
        raise ValueError(
            "Group 2 context DataFrame cannot be empty"
        )

    if context_df["event_id"].isna().any():
        raise ValueError(
            "event_id cannot contain missing values"
        )

    if not context_df["event_id"].is_unique:
        raise ValueError(
            "event_id must be unique in Group 2 context output"
        )

    if required_columns is not None:
        missing = [
            column
            for column in required_columns
            if column not in context_df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required context columns: {missing}"
            )

    return context_df


# ---------------------------------------------------------------------
# Event retrieval
# ---------------------------------------------------------------------

def get_event_context(
    context_df: pd.DataFrame,
    event_id,
) -> pd.Series:
    """
    Retrieve Group 2 context for one event.
    """

    validate_context_dataframe(context_df)

    matches = context_df[
        context_df["event_id"] == event_id
    ]

    if matches.empty:
        raise KeyError(
            f"Event '{event_id}' was not found"
        )

    return matches.iloc[0]


# ---------------------------------------------------------------------
# Batch retrieval
# ---------------------------------------------------------------------

def get_events_context(
    context_df: pd.DataFrame,
    event_ids: Iterable,
) -> pd.DataFrame:
    """
    Retrieve Group 2 context for multiple events.
    """

    validate_context_dataframe(context_df)

    event_ids = list(event_ids)

    if not event_ids:
        raise ValueError(
            "event_ids cannot be empty"
        )

    result = context_df[
        context_df["event_id"].isin(event_ids)
    ].copy()

    return result.reset_index(drop=True)


# ---------------------------------------------------------------------
# Numeric context extraction
# ---------------------------------------------------------------------

def get_numeric_context(
    context_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Return numeric Group 2 context features for one event.
    """

    event = get_event_context(
        context_df,
        event_id,
    )

    numeric_values = {}

    for column, value in event.items():

        if column == "event_id":
            continue

        if pd.api.types.is_numeric_dtype(
            context_df[column]
        ):
            if pd.isna(value):
                numeric_values[column] = None
            else:
                numeric_values[column] = float(value)

    return numeric_values


# ---------------------------------------------------------------------
# Context summary
# ---------------------------------------------------------------------

def summarize_event_context(
    context_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Produce a compact API-friendly summary for one event.
    """

    event = get_event_context(
        context_df,
        event_id,
    )

    summary = {
        "event_id": event_id,
        "feature_count": 0,
        "numeric_feature_count": 0,
        "missing_feature_count": 0,
        "context_features": {},
    }

    for column, value in event.items():

        if column == "event_id":
            continue

        summary["feature_count"] += 1

        if pd.isna(value):
            summary["missing_feature_count"] += 1
            summary["context_features"][column] = None

        elif isinstance(
            value,
            (np.integer, int),
        ):
            summary["numeric_feature_count"] += 1
            summary["context_features"][column] = int(value)

        elif isinstance(
            value,
            (np.floating, float),
        ):
            summary["numeric_feature_count"] += 1
            summary["context_features"][column] = float(value)

        elif isinstance(value, (bool, np.bool_)):
            summary["context_features"][column] = bool(value)

        else:
            summary["context_features"][column] = value

    return summary


# ---------------------------------------------------------------------
# Context statistics
# ---------------------------------------------------------------------

def context_statistics(
    context_df: pd.DataFrame,
) -> dict:
    """
    Generate high-level statistics for Group 2 context data.
    """

    validate_context_dataframe(context_df)

    numeric_columns = context_df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    statistics = {
        "event_count": int(
            context_df["event_id"].nunique()
        ),
        "feature_count": int(
            len(context_df.columns) - 1
        ),
        "numeric_feature_count": int(
            len(numeric_columns)
        ),
        "missing_value_count": int(
            context_df.drop(
                columns=["event_id"]
            ).isna().sum().sum()
        ),
        "columns": context_df.columns.tolist(),
    }

    return statistics


# ---------------------------------------------------------------------
# Health/status summary
# ---------------------------------------------------------------------

def context_data_quality(
    context_df: pd.DataFrame,
) -> dict:
    """
    Return data-quality indicators for API/dashboard use.
    """

    validate_context_dataframe(context_df)

    feature_df = context_df.drop(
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
            context_df["event_id"].nunique()
        ),
        "feature_count": int(
            feature_df.shape[1]
        ),
        "missing_cells": missing_cells,
        "total_cells": int(total_cells),
        "completeness_ratio": float(
            np.clip(completeness, 0.0, 1.0)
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
# API response builders
# ---------------------------------------------------------------------

def build_event_context_response(
    context_df: pd.DataFrame,
    event_id,
) -> dict:
    """
    Build the standard event-context response.
    """

    validate_context_dataframe(
        context_df
    )

    summary = summarize_event_context(
        context_df,
        event_id,
    )

    return {
        "success": True,
        "data": summary,
    }


def build_batch_context_response(
    context_df: pd.DataFrame,
    event_ids: Iterable,
) -> dict:
    """
    Build the standard batch-context response.
    """

    result = get_events_context(
        context_df,
        event_ids,
    )

    return {
        "success": True,
        "count": int(len(result)),
        "data": result.to_dict(
            orient="records"
        ),
    }


def build_context_statistics_response(
    context_df: pd.DataFrame,
) -> dict:
    """
    Build context statistics response.
    """

    return {
        "success": True,
        "data": context_statistics(
            context_df
        ),
    }


def build_context_health_response(
    context_df: pd.DataFrame,
) -> dict:
    """
    Build context data-quality response.
    """

    return {
        "success": True,
        "data": context_data_quality(
            context_df
        ),
    }


# ---------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------

__all__ = [
    "CORE_CONTEXT_COLUMNS",
    "validate_context_dataframe",
    "get_event_context",
    "get_events_context",
    "get_numeric_context",
    "summarize_event_context",
    "context_statistics",
    "context_data_quality",
    "build_event_context_response",
    "build_batch_context_response",
    "build_context_statistics_response",
    "build_context_health_response",
]