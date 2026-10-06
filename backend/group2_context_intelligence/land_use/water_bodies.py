"""
Thermo-Guard
Group 2 - Context Intelligence
Land Use

Water-body context features for thermal events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")

    return pd.to_numeric(df[column], errors="coerce")


def identify_water_bodies(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
) -> pd.DataFrame:
    """Identify events associated with water bodies."""

    result = events.copy()

    if land_use_column not in result.columns:
        result["is_water_body"] = False
        result["water_body_evidence"] = 0.0
        return result

    land_use = (
        result[land_use_column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    water_labels = {
        "water",
        "water_body",
        "waterbody",
        "river",
        "lake",
        "reservoir",
        "pond",
        "canal",
        "wetland",
        "coast",
        "coastal_water",
        "ocean",
        "sea",
        "bay",
        "estuary",
    }

    is_water = land_use.isin(water_labels)

    result["is_water_body"] = is_water
    result["water_body_evidence"] = (
        is_water.astype(float)
    )

    return result


def calculate_water_coverage(
    events: pd.DataFrame,
    percentage_column: str = "water_body_percentage",
) -> pd.DataFrame:
    """Normalize water-body coverage percentage."""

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

    result["water_body_percentage"] = percentage

    result["water_coverage_score"] = (
        percentage / 100.0
    ).fillna(0.0).clip(0.0, 1.0)

    return result


def calculate_water_proximity(
    events: pd.DataFrame,
    distance_column: str = "water_body_distance_km",
) -> pd.DataFrame:
    """Calculate proximity to water bodies."""

    result = events.copy()

    distance = _numeric(
        result,
        distance_column,
    )

    result["water_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["water_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["water_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    result["water_proximity_score"] = (
        np.exp(-distance / 10.0)
    )

    result["water_proximity_score"] = (
        result["water_proximity_score"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


def classify_water_context(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Classify strength of water-body context."""

    result = events.copy()

    evidence = _numeric(
        result,
        "water_body_evidence",
    ).fillna(0.0)

    coverage = _numeric(
        result,
        "water_coverage_score",
    ).fillna(0.0)

    proximity = _numeric(
        result,
        "water_proximity_score",
    ).fillna(0.0)

    score = (
        0.40 * evidence
        + 0.30 * coverage
        + 0.30 * proximity
    ).clip(0.0, 1.0)

    result["water_context_score"] = score

    result["water_context_category"] = np.select(
        [
            score < 0.20,
            score < 0.50,
            score < 0.75,
            score >= 0.75,
        ],
        [
            "no_water_context",
            "weak_water_context",
            "moderate_water_context",
            "strong_water_context",
        ],
        default="unknown",
    )

    return result


def build_water_body_features(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
    percentage_column: str = "water_body_percentage",
    distance_column: str = "water_body_distance_km",
) -> pd.DataFrame:
    """Build complete water-body context features."""

    result = identify_water_bodies(
        events,
        land_use_column=land_use_column,
    )

    result = calculate_water_coverage(
        result,
        percentage_column=percentage_column,
    )

    result = calculate_water_proximity(
        result,
        distance_column=distance_column,
    )

    result = classify_water_context(result)

    return result


def water_body_summary(
    events: pd.DataFrame,
) -> dict:
    """Return water-body context statistics."""

    is_water = (
        events["is_water_body"]
        if "is_water_body" in events.columns
        else pd.Series(False, index=events.index)
    )

    score = _numeric(
        events,
        "water_context_score",
    )

    return {
        "event_count": int(len(events)),
        "water_body_events": int(
            is_water.fillna(False).sum()
        ),
        "non_water_body_events": int(
            (~is_water.fillna(False)).sum()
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
            events["water_context_category"]
            .value_counts()
            .to_dict()
            if "water_context_category" in events.columns
            else {}
        ),
    }