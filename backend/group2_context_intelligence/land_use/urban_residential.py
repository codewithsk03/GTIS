"""
Thermo-Guard
Group 2 - Context Intelligence
Land Use

Urban and residential land context features for thermal events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")

    return pd.to_numeric(df[column], errors="coerce")


def identify_urban_residential(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
) -> pd.DataFrame:
    """Identify events associated with urban or residential land."""

    result = events.copy()

    if land_use_column not in result.columns:
        result["is_urban_residential"] = False
        result["urban_residential_evidence"] = 0.0
        return result

    land_use = (
        result[land_use_column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    urban_labels = {
        "urban",
        "urban_area",
        "residential",
        "residential_area",
        "dense_residential",
        "suburban",
        "built_up",
        "built-up",
        "settlement",
        "city",
        "town",
        "village",
        "urban_residential",
        "mixed_urban",
    }

    is_urban = land_use.isin(urban_labels)

    result["is_urban_residential"] = is_urban
    result["urban_residential_evidence"] = (
        is_urban.astype(float)
    )

    return result


def calculate_urban_residential_coverage(
    events: pd.DataFrame,
    percentage_column: str = "urban_residential_percentage",
) -> pd.DataFrame:
    """Normalize urban/residential coverage percentage."""

    result = events.copy()

    percentage = _numeric(
        result,
        percentage_column,
    )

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

    result["urban_residential_percentage"] = percentage

    result["urban_residential_coverage_score"] = (
        percentage / 100.0
    ).fillna(0.0).clip(0.0, 1.0)

    return result


def calculate_urban_residential_proximity(
    events: pd.DataFrame,
    distance_column: str = "urban_residential_distance_km",
) -> pd.DataFrame:
    """Calculate proximity to urban/residential land."""

    result = events.copy()

    distance = _numeric(
        result,
        distance_column,
    )

    result["urban_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["urban_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["urban_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    result["urban_residential_proximity_score"] = (
        np.exp(-distance / 10.0)
    )

    result["urban_residential_proximity_score"] = (
        result["urban_residential_proximity_score"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


def classify_urban_residential_context(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Classify strength of urban/residential context."""

    result = events.copy()

    evidence = _numeric(
        result,
        "urban_residential_evidence",
    ).fillna(0.0)

    coverage = _numeric(
        result,
        "urban_residential_coverage_score",
    ).fillna(0.0)

    proximity = _numeric(
        result,
        "urban_residential_proximity_score",
    ).fillna(0.0)

    score = (
        0.40 * evidence
        + 0.30 * coverage
        + 0.30 * proximity
    ).clip(0.0, 1.0)

    result["urban_residential_context_score"] = score

    result["urban_residential_context_category"] = np.select(
        [
            score < 0.20,
            score < 0.50,
            score < 0.75,
            score >= 0.75,
        ],
        [
            "no_urban_residential_context",
            "weak_urban_residential_context",
            "moderate_urban_residential_context",
            "strong_urban_residential_context",
        ],
        default="unknown",
    )

    return result


def build_urban_residential_features(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
    percentage_column: str = "urban_residential_percentage",
    distance_column: str = "urban_residential_distance_km",
) -> pd.DataFrame:
    """Build complete urban/residential context features."""

    result = identify_urban_residential(
        events,
        land_use_column=land_use_column,
    )

    result = calculate_urban_residential_coverage(
        result,
        percentage_column=percentage_column,
    )

    result = calculate_urban_residential_proximity(
        result,
        distance_column=distance_column,
    )

    result = classify_urban_residential_context(result)

    return result


def urban_residential_summary(
    events: pd.DataFrame,
) -> dict:
    """Return urban/residential context statistics."""

    is_urban = (
        events["is_urban_residential"]
        if "is_urban_residential" in events.columns
        else pd.Series(False, index=events.index)
    )

    score = _numeric(
        events,
        "urban_residential_context_score",
    )

    return {
        "event_count": int(len(events)),
        "urban_residential_events": int(
            is_urban.fillna(False).sum()
        ),
        "non_urban_residential_events": int(
            (~is_urban.fillna(False)).sum()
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
                "urban_residential_context_category"
            ]
            .value_counts()
            .to_dict()
            if "urban_residential_context_category"
            in events.columns
            else {}
        ),
    }