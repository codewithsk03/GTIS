"""
Persistence Duration Intelligence

Calculates and validates the temporal duration of persistent
thermal sources from the persistence-source output.

Input:
    persistent_source DataFrame

Output:
    event_id
    persistence_first_seen
    persistence_last_seen
    persistence_duration_minutes
    persistence_duration_days
"""

from __future__ import annotations

import pandas as pd
import numpy as np


REQUIRED_COLUMNS = [
    "event_id",
    "persistence_first_seen",
    "persistence_last_seen",
]


OUTPUT_COLUMNS = [
    "event_id",
    "persistence_first_seen",
    "persistence_last_seen",
    "persistence_duration_minutes",
    "persistence_duration_days",
]


def validate_persistence_duration_input(
    df: pd.DataFrame,
) -> None:
    """
    Validate the input DataFrame before duration calculation.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df["event_id"].duplicated().any():
        raise ValueError(
            "event_id must be unique in persistence-source input."
        )


def calculate_persistence_duration(
    persistence_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate persistence duration for each thermal event.

    Duration is calculated as:

        last_seen - first_seen

    and returned in both minutes and days.

    Parameters
    ----------
    persistence_df : pd.DataFrame
        Output produced by persistent_source.py.

    Returns
    -------
    pd.DataFrame
        Duration features for each event.
    """

    validate_persistence_duration_input(
        persistence_df
    )

    result = persistence_df[
        [
            "event_id",
            "persistence_first_seen",
            "persistence_last_seen",
        ]
    ].copy()

    # Ensure timestamps are datetime.
    result["persistence_first_seen"] = pd.to_datetime(
        result["persistence_first_seen"],
        errors="coerce",
    )

    result["persistence_last_seen"] = pd.to_datetime(
        result["persistence_last_seen"],
        errors="coerce",
    )

    # Calculate duration.
    duration = (
        result["persistence_last_seen"]
        - result["persistence_first_seen"]
    )

    result["persistence_duration_minutes"] = (
        duration.dt.total_seconds() / 60.0
    )

    result["persistence_duration_days"] = (
        result["persistence_duration_minutes"] / 1440.0
    )

    # Invalid timestamp combinations should not create
    # negative persistence durations.
    invalid_negative = (
        result["persistence_duration_minutes"] < 0
    )

    if invalid_negative.any():
        raise ValueError(
            "Negative persistence duration detected."
        )

    # Replace non-finite numeric values with NaN.
    numeric_columns = [
        "persistence_duration_minutes",
        "persistence_duration_days",
    ]

    for column in numeric_columns:
        result[column] = result[column].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    return result[OUTPUT_COLUMNS]


def summarize_persistence_duration(
    duration_df: pd.DataFrame,
) -> dict:
    """
    Return summary statistics for persistence duration.
    """

    if not isinstance(duration_df, pd.DataFrame):
        raise TypeError(
            "duration_df must be a pandas DataFrame."
        )

    required = [
        "persistence_duration_minutes",
        "persistence_duration_days",
    ]

    missing = [
        col for col in required
        if col not in duration_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing duration columns: {missing}"
        )

    days = duration_df[
        "persistence_duration_days"
    ].dropna()

    if len(days) == 0:
        return {
            "count": 0,
            "mean_days": np.nan,
            "median_days": np.nan,
            "min_days": np.nan,
            "max_days": np.nan,
            "p95_days": np.nan,
        }

    return {
        "count": int(len(days)),
        "mean_days": float(days.mean()),
        "median_days": float(days.median()),
        "min_days": float(days.min()),
        "max_days": float(days.max()),
        "p95_days": float(days.quantile(0.95)),
    }