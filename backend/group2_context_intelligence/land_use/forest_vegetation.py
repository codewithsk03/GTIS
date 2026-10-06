"""
Thermo-Guard
Group 2 - Context Intelligence
Land Use

Forest and vegetation context features for thermal events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")

    return pd.to_numeric(df[column], errors="coerce")


def identify_forest_vegetation(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
) -> pd.DataFrame:
    """Identify events associated with forest or vegetation."""

    result = events.copy()

    if land_use_column not in result.columns:
        result["is_forest_vegetation"] = False
        result["forest_vegetation_evidence"] = 0.0
        return result

    land_use = (
        result[land_use_column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    forest_labels = {
        "forest",
        "dense_forest",
        "deciduous_forest",
        "evergreen_forest",
        "mixed_forest",
        "woodland",
        "shrubland",
        "grassland",
        "vegetation",
        "natural_vegetation",
        "sparse_vegetation",
        "savanna",
    }

    is_forest = land_use.isin(forest_labels)

    result["is_forest_vegetation"] = is_forest
    result["forest_vegetation_evidence"] = (
        is_forest.astype(float)
    )

    return result


def calculate_forest_vegetation_coverage(
    events: pd.DataFrame,
    percentage_column: str = "forest_vegetation_percentage",
) -> pd.DataFrame:
    """Normalize forest/vegetation coverage percentage."""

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

    result["forest_vegetation_percentage"] = percentage

    result["forest_vegetation_coverage_score"] = (
        percentage / 100.0
    ).fillna(0.0).clip(0.0, 1.0)

    return result


def calculate_forest_vegetation_proximity(
    events: pd.DataFrame,
    distance_column: str = "forest_vegetation_distance_km",
) -> pd.DataFrame:
    """Calculate proximity to forest/vegetation."""

    result = events.copy()

    distance = _numeric(
        result,
        distance_column,
    )

    result["forest_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["forest_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["forest_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    result["forest_vegetation_proximity_score"] = (
        np.exp(-distance / 10.0)
    )

    result["forest_vegetation_proximity_score"] = (
        result["forest_vegetation_proximity_score"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


def classify_forest_vegetation_context(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Classify strength of forest/vegetation context."""

    result = events.copy()

    evidence = _numeric(
        result,
        "forest_vegetation_evidence",
    ).fillna(0.0)

    coverage = _numeric(
        result,
        "forest_vegetation_coverage_score",
    ).fillna(0.0)

    proximity = _numeric(
        result,
        "forest_vegetation_proximity_score",
    ).fillna(0.0)

    score = (
        0.40 * evidence
        + 0.30 * coverage
        + 0.30 * proximity
    ).clip(0.0, 1.0)

    result["forest_vegetation_context_score"] = score

    result["forest_vegetation_context_category"] = np.select(
        [
            score < 0.20,
            score < 0.50,
            score < 0.75,
            score >= 0.75,
        ],
        [
            "no_forest_vegetation_context",
            "weak_forest_vegetation_context",
            "moderate_forest_vegetation_context",
            "strong_forest_vegetation_context",
        ],
        default="unknown",
    )

    return result


def build_forest_vegetation_features(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
    percentage_column: str = "forest_vegetation_percentage",
    distance_column: str = "forest_vegetation_distance_km",
) -> pd.DataFrame:
    """Build complete forest/vegetation context features."""

    result = identify_forest_vegetation(
        events,
        land_use_column=land_use_column,
    )

    result = calculate_forest_vegetation_coverage(
        result,
        percentage_column=percentage_column,
    )

    result = calculate_forest_vegetation_proximity(
        result,
        distance_column=distance_column,
    )

    result = classify_forest_vegetation_context(result)

    return result


def forest_vegetation_summary(
    events: pd.DataFrame,
) -> dict:
    """Return forest/vegetation context statistics."""

    is_forest = (
        events["is_forest_vegetation"]
        if "is_forest_vegetation" in events.columns
        else pd.Series(False, index=events.index)
    )

    score = _numeric(
        events,
        "forest_vegetation_context_score",
    )

    return {
        "event_count": int(len(events)),
        "forest_vegetation_events": int(
            is_forest.fillna(False).sum()
        ),
        "non_forest_vegetation_events": int(
            (~is_forest.fillna(False)).sum()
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
                "forest_vegetation_context_category"
            ]
            .value_counts()
            .to_dict()
            if "forest_vegetation_context_category"
            in events.columns
            else {}
        ),
    }