"""
Thermo-Guard
Group 2 - Context Intelligence
Land Use

Industrial land context features for thermal events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")

    return pd.to_numeric(df[column], errors="coerce")


def identify_industrial_land(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
) -> pd.DataFrame:
    """Identify events associated with industrial land."""

    result = events.copy()

    if land_use_column not in result.columns:
        result["is_industrial_land"] = False
        result["industrial_land_evidence"] = 0.0
        return result

    land_use = (
        result[land_use_column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    industrial_labels = {
        "industrial",
        "industrial_land",
        "industrial_zone",
        "industrial_area",
        "manufacturing",
        "factory",
        "heavy_industry",
        "light_industry",
        "industrial_estate",
        "industrial_park",
    }

    is_industrial = land_use.isin(industrial_labels)

    result["is_industrial_land"] = is_industrial

    result["industrial_land_evidence"] = (
        is_industrial.astype(float)
    )

    return result


def calculate_industrial_coverage(
    events: pd.DataFrame,
    percentage_column: str = "industrial_land_percentage",
) -> pd.DataFrame:
    """Normalize industrial-land coverage percentage."""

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

    result["industrial_land_percentage"] = percentage

    result["industrial_coverage_score"] = (
        percentage / 100.0
    ).fillna(0.0).clip(0.0, 1.0)

    return result


def calculate_industrial_proximity(
    events: pd.DataFrame,
    distance_column: str = "industrial_land_distance_km",
) -> pd.DataFrame:
    """Calculate proximity to industrial land."""

    result = events.copy()

    distance = _numeric(
        result,
        distance_column,
    )

    result["industrial_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["industrial_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["industrial_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    result["industrial_proximity_score"] = (
        np.exp(-distance / 10.0)
    )

    result["industrial_proximity_score"] = (
        result["industrial_proximity_score"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


def classify_industrial_context(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Classify the strength of industrial-land context."""

    result = events.copy()

    evidence = _numeric(
        result,
        "industrial_land_evidence",
    ).fillna(0.0)

    coverage = _numeric(
        result,
        "industrial_coverage_score",
    ).fillna(0.0)

    proximity = _numeric(
        result,
        "industrial_proximity_score",
    ).fillna(0.0)

    score = (
        0.40 * evidence
        + 0.30 * coverage
        + 0.30 * proximity
    ).clip(0.0, 1.0)

    result["industrial_land_context_score"] = score

    result["industrial_land_context_category"] = np.select(
        [
            score < 0.20,
            score < 0.50,
            score < 0.75,
            score >= 0.75,
        ],
        [
            "no_industrial_context",
            "weak_industrial_context",
            "moderate_industrial_context",
            "strong_industrial_context",
        ],
        default="unknown",
    )

    return result


def build_industrial_land_features(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
    percentage_column: str = "industrial_land_percentage",
    distance_column: str = "industrial_land_distance_km",
) -> pd.DataFrame:
    """Build complete industrial-land context features."""

    result = identify_industrial_land(
        events,
        land_use_column=land_use_column,
    )

    result = calculate_industrial_coverage(
        result,
        percentage_column=percentage_column,
    )

    result = calculate_industrial_proximity(
        result,
        distance_column=distance_column,
    )

    result = classify_industrial_context(result)

    return result


def industrial_land_summary(
    events: pd.DataFrame,
) -> dict:
    """Return industrial-land context statistics."""

    is_industrial = (
        events["is_industrial_land"]
        if "is_industrial_land" in events.columns
        else pd.Series(False, index=events.index)
    )

    score = _numeric(
        events,
        "industrial_land_context_score",
    )

    return {
        "event_count": int(len(events)),
        "industrial_land_events": int(
            is_industrial.fillna(False).sum()
        ),
        "non_industrial_land_events": int(
            (~is_industrial.fillna(False)).sum()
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
                "industrial_land_context_category"
            ]
            .value_counts()
            .to_dict()
            if "industrial_land_context_category"
            in events.columns
            else {}
        ),
    }