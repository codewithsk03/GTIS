"""
Persistence Spatial Stability Analysis

Standardizes the spatial stability signal generated during
persistent-source analysis.

The current persistence checkpoint contains the validated
event-level spatial stability metric, while the original
observation-level coordinates are not retained in that
checkpoint. Therefore this module does not recompute a
global centroid from event-level mean coordinates.

This preserves the original persistence spatial-stability
semantics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "event_id",
    "persistence_location_count",
    "persistence_spatial_stability",
]


OUTPUT_COLUMNS = [
    "event_id",
    "persistence_location_count",
    "persistence_spatial_stability_score",
    "persistence_spatial_stability_category",
]


def validate_spatial_stability_input(
    df: pd.DataFrame,
) -> None:
    """Validate input required for spatial stability analysis."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = [
        column
        for column in REQUIRED_COLUMNS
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
            "event_id must be unique."
        )


def calculate_spatial_stability(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the persistence spatial-stability feature output.

    The source metric is the validated
    `persistence_spatial_stability` value produced by the
    persistent-source analysis.

    Score interpretation:
        1.0 -> highly spatially stable
        0.0 -> spatially unstable

    No global spatial centroid is calculated here.
    """

    validate_spatial_stability_input(df)

    location_count = pd.to_numeric(
        df["persistence_location_count"],
        errors="coerce",
    )

    stability_score = pd.to_numeric(
        df["persistence_spatial_stability"],
        errors="coerce",
    )

    stability_score = stability_score.clip(
        lower=0.0,
        upper=1.0,
    )

    categories = np.full(
        len(df),
        "insufficient",
        dtype=object,
    )

    valid = np.isfinite(
        stability_score.to_numpy(dtype=float)
    )

    high = (
        valid
        & (stability_score.to_numpy(dtype=float) >= 0.75)
    )

    moderate = (
        valid
        & (stability_score.to_numpy(dtype=float) >= 0.40)
        & (stability_score.to_numpy(dtype=float) < 0.75)
    )

    low = (
        valid
        & (stability_score.to_numpy(dtype=float) < 0.40)
    )

    categories[high] = "high"
    categories[moderate] = "moderate"
    categories[low] = "low"

    result = pd.DataFrame(
        {
            "event_id": df["event_id"].to_numpy(
                copy=True
            ),
            "persistence_location_count": (
                location_count.to_numpy()
            ),
            "persistence_spatial_stability_score": (
                stability_score.to_numpy()
            ),
            "persistence_spatial_stability_category": (
                categories
            ),
        }
    )

    return result[OUTPUT_COLUMNS]


def summarize_spatial_stability(
    df: pd.DataFrame,
) -> dict:
    """Return summary statistics for spatial stability."""

    required = [
        "persistence_spatial_stability_score",
        "persistence_spatial_stability_category",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required output columns: {missing}"
        )

    score = pd.to_numeric(
        df["persistence_spatial_stability_score"],
        errors="coerce",
    )

    return {
        "count": int(len(df)),
        "mean_stability_score": float(
            score.mean()
        ),
        "median_stability_score": float(
            score.median()
        ),
        "p95_stability_score": float(
            score.quantile(0.95)
        ),
        "high_stability_count": int(
            (
                df[
                    "persistence_spatial_stability_category"
                ] == "high"
            ).sum()
        ),
        "moderate_stability_count": int(
            (
                df[
                    "persistence_spatial_stability_category"
                ] == "moderate"
            ).sum()
        ),
        "low_stability_count": int(
            (
                df[
                    "persistence_spatial_stability_category"
                ] == "low"
            ).sum()
        ),
        "insufficient_count": int(
            (
                df[
                    "persistence_spatial_stability_category"
                ] == "insufficient"
            ).sum()
        ),
    }