"""
Persistence Frequency Analysis

Calculates how frequently a thermal source is observed
during its historical persistence span.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "event_id",
    "persistence_first_seen",
    "persistence_last_seen",
    "persistence_observation_count",
    "persistence_active_days",
]


OUTPUT_COLUMNS = [
    "event_id",
    "persistence_observation_count",
    "persistence_active_days",
    "persistence_duration_days",
    "persistence_observations_per_day",
    "persistence_active_day_ratio",
    "persistence_frequency_category",
]


def validate_persistence_frequency_input(
    df: pd.DataFrame,
) -> None:
    """
    Validate input dataframe required for persistence frequency analysis.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Input dataframe is empty.")

    if not df["event_id"].is_unique:
        raise ValueError(
            "event_id must be unique for persistence frequency analysis."
        )


def calculate_persistence_frequency(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate persistence observation frequency.

    Frequency is represented using:
    - observations per historical persistence day
    - active-day ratio
    - categorical frequency interpretation

    Historical persistence duration is calculated from:
    persistence_first_seen -> persistence_last_seen

    This is NOT continuous fire duration.
    """

    validate_persistence_frequency_input(df)

    result = pd.DataFrame(
        {
            "event_id": df["event_id"].to_numpy(copy=True),
            "persistence_observation_count": (
                pd.to_numeric(
                    df["persistence_observation_count"],
                    errors="coerce",
                ).to_numpy()
            ),
            "persistence_active_days": (
                pd.to_numeric(
                    df["persistence_active_days"],
                    errors="coerce",
                ).to_numpy()
            ),
        }
    )

    first_seen = pd.to_datetime(
        df["persistence_first_seen"],
        errors="coerce",
    )

    last_seen = pd.to_datetime(
        df["persistence_last_seen"],
        errors="coerce",
    )

    duration_days = (
        (last_seen - first_seen)
        .dt.total_seconds()
        .to_numpy(dtype=float)
        / 86400.0
    )

    result["persistence_duration_days"] = duration_days

    observation_count = result[
        "persistence_observation_count"
    ].to_numpy(dtype=float)

    active_days = result[
        "persistence_active_days"
    ].to_numpy(dtype=float)

    # Avoid division by zero for sources observed only once.
    # A zero-day historical span is treated as one observation day
    # for frequency normalization.
    effective_days = np.maximum(duration_days, 1.0)

    observations_per_day = (
        observation_count / effective_days
    )

    result["persistence_observations_per_day"] = (
        observations_per_day
    )

    # Active-day ratio over the historical persistence span.
    result["persistence_active_day_ratio"] = (
        active_days / effective_days
    )

    # Prevent numerical values slightly above 1 because of
    # timestamp/rounding edge cases.
    result["persistence_active_day_ratio"] = (
        result["persistence_active_day_ratio"]
        .clip(lower=0.0, upper=1.0)
    )

    frequency = result[
        "persistence_observations_per_day"
    ].to_numpy(dtype=float)

    active_ratio = result[
        "persistence_active_day_ratio"
    ].to_numpy(dtype=float)

    categories = np.full(
        len(result),
        "insufficient",
        dtype=object,
    )

    valid = (
        np.isfinite(frequency)
        & np.isfinite(active_ratio)
        & (frequency >= 0)
    )

    # Frequency interpretation combines observation density
    # and active-day coverage.
    high = valid & (
        (frequency >= 1.0)
        | (active_ratio >= 0.50)
    )

    moderate = valid & (
        ~high
        & (
            (frequency >= 0.25)
            | (active_ratio >= 0.20)
        )
    )

    low = valid & (
        ~high
        & ~moderate
    )

    categories[low] = "low"
    categories[moderate] = "moderate"
    categories[high] = "high"

    result["persistence_frequency_category"] = categories

    return result[OUTPUT_COLUMNS]


def summarize_persistence_frequency(
    df: pd.DataFrame,
) -> dict:
    """
    Generate summary statistics for persistence frequency.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    required_output = [
        "persistence_observations_per_day",
        "persistence_active_day_ratio",
        "persistence_frequency_category",
    ]

    missing = [
        column for column in required_output
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required output columns: {missing}"
        )

    frequency = pd.to_numeric(
        df["persistence_observations_per_day"],
        errors="coerce",
    )

    active_ratio = pd.to_numeric(
        df["persistence_active_day_ratio"],
        errors="coerce",
    )

    return {
        "count": int(len(df)),
        "mean_observations_per_day": float(
            frequency.mean()
        ),
        "median_observations_per_day": float(
            frequency.median()
        ),
        "p95_observations_per_day": float(
            frequency.quantile(0.95)
        ),
        "mean_active_day_ratio": float(
            active_ratio.mean()
        ),
        "median_active_day_ratio": float(
            active_ratio.median()
        ),
        "high_frequency_count": int(
            (df["persistence_frequency_category"] == "high").sum()
        ),
        "moderate_frequency_count": int(
            (df["persistence_frequency_category"] == "moderate").sum()
        ),
        "low_frequency_count": int(
            (df["persistence_frequency_category"] == "low").sum()
        ),
        "insufficient_count": int(
            (df["persistence_frequency_category"] == "insufficient").sum()
        ),
    }