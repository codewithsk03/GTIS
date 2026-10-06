"""
Wildfire Context API utilities.

Provides retrieval, validation, statistics, data-quality checks,
and response builders for Group 2 wildfire-context features.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_wildfire_dataframe(
    df: pd.DataFrame,
    required_columns: Optional[Iterable[str]] = None,
) -> bool:
    """
    Validate a wildfire-context DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Wildfire context feature DataFrame.
    required_columns : iterable[str], optional
        Columns that must be present.

    Returns
    -------
    bool
        True when validation succeeds.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If required columns are missing or event_id is invalid.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if df.empty:
        raise ValueError("Wildfire DataFrame must not be empty")

    if required_columns is not None:
        missing = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required wildfire columns: {missing}"
            )

    if "event_id" in df.columns:
        if df["event_id"].isna().any():
            raise ValueError("event_id contains missing values")

        if df["event_id"].duplicated().any():
            raise ValueError("event_id must be unique")

    return True


# ---------------------------------------------------------------------
# Event retrieval
# ---------------------------------------------------------------------

def get_event_wildfire_context(
    df: pd.DataFrame,
    event_id: Any,
) -> pd.DataFrame:
    """
    Retrieve wildfire context for a single event.
    """

    validate_wildfire_dataframe(df)

    if "event_id" not in df.columns:
        raise ValueError("event_id column is required")

    result = df[df["event_id"] == event_id].copy()

    return result.reset_index(drop=True)


def get_events_wildfire_context(
    df: pd.DataFrame,
    event_ids: Iterable[Any],
) -> pd.DataFrame:
    """
    Retrieve wildfire context for multiple events.
    """

    validate_wildfire_dataframe(df)

    if "event_id" not in df.columns:
        raise ValueError("event_id column is required")

    event_ids = list(event_ids)

    result = df[df["event_id"].isin(event_ids)].copy()

    return result.reset_index(drop=True)


# ---------------------------------------------------------------------
# Numeric context extraction
# ---------------------------------------------------------------------

def get_numeric_wildfire_context(
    df: pd.DataFrame,
    exclude_event_id: bool = True,
) -> pd.DataFrame:
    """
    Return numeric wildfire-context features.
    """

    validate_wildfire_dataframe(df)

    numeric_df = df.select_dtypes(include=[np.number]).copy()

    if exclude_event_id and "event_id" in numeric_df.columns:
        numeric_df = numeric_df.drop(columns=["event_id"])

    return numeric_df


# ---------------------------------------------------------------------
# Context summary
# ---------------------------------------------------------------------

def summarize_wildfire_context(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Summarize wildfire-context feature types and basic statistics.
    """

    validate_wildfire_dataframe(df)

    feature_columns = [
        column for column in df.columns
        if column != "event_id"
    ]

    numeric_columns = []
    categorical_columns = []
    datetime_columns = []

    for column in feature_columns:
        series = df[column]

        # bool is intentionally categorical/contextual rather than
        # being treated as a numeric measurement in the summary.
        if pd.api.types.is_bool_dtype(series):
            categorical_columns.append(column)
        elif pd.api.types.is_numeric_dtype(series):
            numeric_columns.append(column)
        elif pd.api.types.is_datetime64_any_dtype(series):
            datetime_columns.append(column)
        else:
            categorical_columns.append(column)

    summary: Dict[str, Any] = {
        "event_count": int(df["event_id"].nunique())
        if "event_id" in df.columns
        else int(len(df)),
        "row_count": int(len(df)),
        "feature_count": int(len(feature_columns)),
        "numeric_feature_count": int(len(numeric_columns)),
        "categorical_feature_count": int(len(categorical_columns)),
        "datetime_feature_count": int(len(datetime_columns)),
        "numeric_features": numeric_columns,
        "categorical_features": categorical_columns,
        "datetime_features": datetime_columns,
    }

    return summary


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

def wildfire_statistics(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Calculate descriptive statistics for wildfire-context features.
    """

    validate_wildfire_dataframe(df)

    numeric_df = get_numeric_wildfire_context(df)

    statistics: Dict[str, Any] = {
        "event_count": (
            int(df["event_id"].nunique())
            if "event_id" in df.columns
            else int(len(df))
        ),
        "row_count": int(len(df)),
        "numeric_feature_count": int(len(numeric_df.columns)),
        "features": {},
    }

    for column in numeric_df.columns:
        series = pd.to_numeric(
            numeric_df[column],
            errors="coerce",
        )

        valid = series.dropna()

        if valid.empty:
            statistics["features"][column] = {
                "count": 0,
                "missing_count": int(series.isna().sum()),
                "mean": None,
                "median": None,
                "min": None,
                "max": None,
                "std": None,
            }
            continue

        statistics["features"][column] = {
            "count": int(valid.count()),
            "missing_count": int(series.isna().sum()),
            "mean": float(valid.mean()),
            "median": float(valid.median()),
            "min": float(valid.min()),
            "max": float(valid.max()),
            "std": (
                float(valid.std())
                if len(valid) > 1
                else 0.0
            ),
        }

    return statistics


# ---------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------

def wildfire_data_quality(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Calculate data-quality metrics for wildfire context.
    """

    validate_wildfire_dataframe(df)

    total_cells = int(df.shape[0] * df.shape[1])
    missing_cells = int(df.isna().sum().sum())

    completeness = (
        1.0
        if total_cells == 0
        else 1.0 - (missing_cells / total_cells)
    )

    feature_missingness = {}

    for column in df.columns:
        missing_count = int(df[column].isna().sum())

        feature_missingness[column] = {
            "missing_count": missing_count,
            "missing_ratio": float(
                missing_count / len(df)
            ),
        }

    quality_status = (
        "healthy"
        if completeness >= 0.95
        else "warning"
        if completeness >= 0.80
        else "poor"
    )

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_cells": missing_cells,
        "total_cells": total_cells,
        "completeness": float(completeness),
        "quality_status": quality_status,
        "feature_missingness": feature_missingness,
    }


# ---------------------------------------------------------------------
# Wildfire indicators
# ---------------------------------------------------------------------

def get_wildfire_indicators(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Extract wildfire-related indicator features when available.

    The function does not assume a fixed wildfire module output schema.
    It searches for commonly used indicator columns and returns those
    that are actually present.
    """

    validate_wildfire_dataframe(df)

    indicator_keywords = (
        "wildfire",
        "forest",
        "agricultural",
        "burned",
        "spread",
        "gwis",
        "natural_fire",
        "post_fire",
        "verification",
    )

    indicators: Dict[str, Any] = {}

    for column in df.columns:
        if column == "event_id":
            continue

        column_lower = column.lower()

        if any(
            keyword in column_lower
            for keyword in indicator_keywords
        ):
            indicators[column] = df[column].tolist()

    return {
        "indicator_count": int(len(indicators)),
        "indicators": indicators,
    }


# ---------------------------------------------------------------------
# Response builders
# ---------------------------------------------------------------------

def build_event_wildfire_response(
    df: pd.DataFrame,
    event_id: Any,
) -> Dict[str, Any]:
    """
    Build an API-style response for one event.
    """

    event_df = get_event_wildfire_context(
        df=df,
        event_id=event_id,
    )

    if event_df.empty:
        return {
            "success": False,
            "event_id": event_id,
            "data": None,
            "message": "Event not found",
        }

    record = event_df.iloc[0].to_dict()

    return {
        "success": True,
        "event_id": event_id,
        "data": record,
        "message": "Wildfire context retrieved successfully",
    }


def build_batch_wildfire_response(
    df: pd.DataFrame,
    event_ids: Optional[Iterable[Any]] = None,
) -> Dict[str, Any]:
    """
    Build an API-style batch response.
    """

    if event_ids is None:
        result = df.copy()
    else:
        result = get_events_wildfire_context(
            df=df,
            event_ids=event_ids,
        )

    return {
        "success": True,
        "event_count": (
            int(result["event_id"].nunique())
            if "event_id" in result.columns
            else int(len(result))
        ),
        "row_count": int(len(result)),
        "data": result.to_dict(orient="records"),
        "message": "Wildfire context retrieved successfully",
    }


def build_wildfire_statistics_response(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Build API response containing wildfire statistics.
    """

    return {
        "success": True,
        "data": wildfire_statistics(df),
        "message": "Wildfire statistics generated successfully",
    }


def build_wildfire_health_response(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Build API response containing wildfire data-quality information.
    """

    quality = wildfire_data_quality(df)

    return {
        "success": True,
        "healthy": quality["quality_status"] == "healthy",
        "data": quality,
        "message": "Wildfire data health checked successfully",
    }


__all__ = [
    "validate_wildfire_dataframe",
    "get_event_wildfire_context",
    "get_events_wildfire_context",
    "get_numeric_wildfire_context",
    "summarize_wildfire_context",
    "wildfire_statistics",
    "wildfire_data_quality",
    "get_wildfire_indicators",
    "build_event_wildfire_response",
    "build_batch_wildfire_response",
    "build_wildfire_statistics_response",
    "build_wildfire_health_response",
]