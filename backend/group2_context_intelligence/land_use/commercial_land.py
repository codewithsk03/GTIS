"""
Thermo-Guard
Group 2 - Context Intelligence
Land Use

Commercial land context features for thermal events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")

    return pd.to_numeric(df[column], errors="coerce")


def identify_commercial_land(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
) -> pd.DataFrame:
    """Identify events associated with commercial land."""

    result = events.copy()

    if land_use_column not in result.columns:
        result["is_commercial_land"] = False
        result["commercial_land_evidence"] = 0.0
        return result

    land_use = (
        result[land_use_column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    commercial_labels = {
        "commercial",
        "commercial_land",
        "retail",
        "shopping",
        "market",
        "office",
        "business",
        "commercial_zone",
        "mixed_commercial",
    }

    is_commercial = land_use.isin(commercial_labels)

    result["is_commercial_land"] = is_commercial
    result["commercial_land_evidence"] = (
        is_commercial.astype(float)
    )

    return result


def calculate_commercial_coverage(
    events: pd.DataFrame,
    percentage_column: str = "commercial_land_percentage",
) -> pd.DataFrame:
    """Normalize commercial-land coverage percentage."""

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

    result["commercial_land_percentage"] = percentage

    result["commercial_coverage_score"] = (
        percentage / 100.0
    ).fillna(0.0).clip(0.0, 1.0)

    return result


def calculate_commercial_proximity(
    events: pd.DataFrame,
    distance_column: str = "commercial_land_distance_km",
) -> pd.DataFrame:
    """Calculate proximity to commercial land."""

    result = events.copy()

    distance = _numeric(
        result,
        distance_column,
    )

    result["commercial_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["commercial_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["commercial_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    result["commercial_proximity_score"] = (
        np.exp(-distance / 10.0)
    )

    result["commercial_proximity_score"] = (
        result["commercial_proximity_score"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


def classify_commercial_context(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Classify the strength of commercial-land context."""

    result = events.copy()

    evidence = _numeric(
        result,
        "commercial_land_evidence",
    ).fillna(0.0)

    coverage = _numeric(
        result,
        "commercial_coverage_score",
    ).fillna(0.0)

    proximity = _numeric(
        result,
        "commercial_proximity_score",
    ).fillna(0.0)

    score = (
        0.40 * evidence
        + 0.30 * coverage
        + 0.30 * proximity
    ).clip(0.0, 1.0)

    result["commercial_context_score"] = score

    result["commercial_context_category"] = np.select(
        [
            score < 0.20,
            score < 0.50,
            score < 0.75,
            score >= 0.75,
        ],
        [
            "no_commercial_context",
            "weak_commercial_context",
            "moderate_commercial_context",
            "strong_commercial_context",
        ],
        default="unknown",
    )

    return result


def build_commercial_land_features(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
    percentage_column: str = "commercial_land_percentage",
    distance_column: str = "commercial_land_distance_km",
) -> pd.DataFrame:
    """Build complete commercial-land context features."""

    result = identify_commercial_land(
        events,
        land_use_column=land_use_column,
    )

    result = calculate_commercial_coverage(
        result,
        percentage_column=percentage_column,
    )

    result = calculate_commercial_proximity(
        result,
        distance_column=distance_column,
    )

    result = classify_commercial_context(result)

    return result


def commercial_land_summary(
    events: pd.DataFrame,
) -> dict:
    """Return commercial-land context statistics."""

    is_commercial = (
        events["is_commercial_land"]
        if "is_commercial_land" in events.columns
        else pd.Series(False, index=events.index)
    )

    score = _numeric(
        events,
        "commercial_context_score",
    )

    return {
        "event_count": int(len(events)),
        "commercial_land_events": int(
            is_commercial.fillna(False).sum()
        ),
        "non_commercial_land_events": int(
            (~is_commercial.fillna(False)).sum()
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
            events["commercial_context_category"]
            .value_counts()
            .to_dict()
            if "commercial_context_category" in events.columns
            else {}
        ),
    }