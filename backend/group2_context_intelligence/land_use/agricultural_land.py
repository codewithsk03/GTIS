"""
Thermo-Guard
Group 2 - Context Intelligence
Land Use

Agricultural land context features for thermal events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _numeric(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    if column not in df.columns:
        return pd.Series(
            np.nan,
            index=df.index,
            dtype="float64",
        )

    return pd.to_numeric(
        df[column],
        errors="coerce",
    )


# ---------------------------------------------------------------------
# Agricultural land identification
# ---------------------------------------------------------------------

def identify_agricultural_land(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
) -> pd.DataFrame:
    """
    Identify whether an event is associated with agricultural land.

    Supports common land-use labels.
    """

    result = events.copy()

    if land_use_column not in result.columns:
        result["is_agricultural_land"] = False
        result["agricultural_land_evidence"] = 0.0
        return result

    land_use = (
        result[land_use_column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    agricultural_labels = {
        "agriculture",
        "agricultural",
        "cropland",
        "crop",
        "farmland",
        "farm",
        "cultivated_land",
        "cultivated",
        "paddy",
        "rice_field",
        "wheat_field",
    }

    is_agricultural = land_use.isin(
        agricultural_labels
    )

    result["is_agricultural_land"] = (
        is_agricultural
    )

    result["agricultural_land_evidence"] = (
        is_agricultural.astype(float)
    )

    return result


# ---------------------------------------------------------------------
# Agricultural coverage
# ---------------------------------------------------------------------

def calculate_agricultural_coverage(
    events: pd.DataFrame,
    agricultural_percentage_column: str = (
        "agricultural_land_percentage"
    ),
) -> pd.DataFrame:
    """
    Normalize agricultural land percentage.
    """

    result = events.copy()

    percentage = _numeric(
        result,
        agricultural_percentage_column,
    )

    # Support fractions such as 0.45.
    percentage = np.where(
        percentage.between(0, 1),
        percentage * 100.0,
        percentage,
    )

    percentage = pd.Series(
        percentage,
        index=result.index,
        dtype="float64",
    ).clip(0.0, 100.0)

    result["agricultural_land_percentage"] = (
        percentage
    )

    result["agricultural_coverage_score"] = (
        percentage / 100.0
    ).fillna(0.0).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Agricultural proximity
# ---------------------------------------------------------------------

def calculate_agricultural_proximity(
    events: pd.DataFrame,
    agricultural_distance_column: str = (
        "agricultural_distance_km"
    ),
) -> pd.DataFrame:
    """
    Create agricultural-land proximity features.
    """

    result = events.copy()

    distance = _numeric(
        result,
        agricultural_distance_column,
    )

    result["agricultural_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["agricultural_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["agricultural_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    result["agricultural_proximity_score"] = (
        np.exp(
            -distance / 10.0
        )
    )

    result["agricultural_proximity_score"] = (
        result[
            "agricultural_proximity_score"
        ]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


# ---------------------------------------------------------------------
# Agricultural context category
# ---------------------------------------------------------------------

def classify_agricultural_context(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Classify strength of agricultural context."""

    result = events.copy()

    evidence = (
        _numeric(
            result,
            "agricultural_land_evidence",
        )
        .fillna(0.0)
    )

    coverage = (
        _numeric(
            result,
            "agricultural_coverage_score",
        )
        .fillna(0.0)
    )

    proximity = (
        _numeric(
            result,
            "agricultural_proximity_score",
        )
        .fillna(0.0)
    )

    score = (
        0.40 * evidence
        + 0.30 * coverage
        + 0.30 * proximity
    ).clip(0.0, 1.0)

    result["agricultural_context_score"] = score

    result["agricultural_context_category"] = (
        np.select(
            [
                score < 0.20,
                score < 0.50,
                score < 0.75,
                score >= 0.75,
            ],
            [
                "no_agricultural_context",
                "weak_agricultural_context",
                "moderate_agricultural_context",
                "strong_agricultural_context",
            ],
            default="unknown",
        )
    )

    return result


# ---------------------------------------------------------------------
# Complete builder
# ---------------------------------------------------------------------

def build_agricultural_land_features(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
    agricultural_percentage_column: str = (
        "agricultural_land_percentage"
    ),
    agricultural_distance_column: str = (
        "agricultural_distance_km"
    ),
) -> pd.DataFrame:
    """Build complete agricultural-land context features."""

    result = identify_agricultural_land(
        events,
        land_use_column=land_use_column,
    )

    result = calculate_agricultural_coverage(
        result,
        agricultural_percentage_column=(
            agricultural_percentage_column
        ),
    )

    result = calculate_agricultural_proximity(
        result,
        agricultural_distance_column=(
            agricultural_distance_column
        ),
    )

    result = classify_agricultural_context(
        result
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def agricultural_land_summary(
    events: pd.DataFrame,
) -> dict:
    """Return agricultural context statistics."""

    agricultural = (
        events["is_agricultural_land"]
        if "is_agricultural_land"
        in events.columns
        else pd.Series(
            False,
            index=events.index,
        )
    )

    score = _numeric(
        events,
        "agricultural_context_score",
    )

    return {
        "event_count": int(len(events)),
        "agricultural_events": int(
            agricultural.fillna(False).sum()
        ),
        "non_agricultural_events": int(
            (~agricultural.fillna(False)).sum()
        ),
        "mean_context_score": (
            float(score.mean())
            if score.notna().any()
            else np.nan
        ),
        "max_context_score": (
            float(score.max())
            if score.notna().any()
            else np.nan
        ),
        "categories": (
            events[
                "agricultural_context_category"
            ]
            .value_counts()
            .to_dict()
            if "agricultural_context_category"
            in events.columns
            else {}
        ),
    }