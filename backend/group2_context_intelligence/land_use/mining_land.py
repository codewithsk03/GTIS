"""
Thermo-Guard
Group 2 - Context Intelligence
Land Use

Mining-land context features for thermal events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")

    return pd.to_numeric(df[column], errors="coerce")


def identify_mining_land(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
) -> pd.DataFrame:
    """Identify events associated with mining land."""

    result = events.copy()

    if land_use_column not in result.columns:
        result["is_mining_land"] = False
        result["mining_land_evidence"] = 0.0
        return result

    land_use = (
        result[land_use_column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    mining_labels = {
        "mining",
        "mining_land",
        "mine",
        "open_pit_mine",
        "open_cast_mine",
        "coal_mine",
        "iron_ore_mine",
        "quarry",
        "extractive_industry",
        "mineral_extraction",
        "mineral_mining",
        "surface_mining",
    }

    is_mining = land_use.isin(mining_labels)

    result["is_mining_land"] = is_mining
    result["mining_land_evidence"] = (
        is_mining.astype(float)
    )

    return result


def calculate_mining_coverage(
    events: pd.DataFrame,
    percentage_column: str = "mining_land_percentage",
) -> pd.DataFrame:
    """Normalize mining-land coverage percentage."""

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

    result["mining_land_percentage"] = percentage

    result["mining_coverage_score"] = (
        percentage / 100.0
    ).fillna(0.0).clip(0.0, 1.0)

    return result


def calculate_mining_proximity(
    events: pd.DataFrame,
    distance_column: str = "mining_land_distance_km",
) -> pd.DataFrame:
    """Calculate proximity to mining land."""

    result = events.copy()

    distance = _numeric(
        result,
        distance_column,
    )

    result["mining_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["mining_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["mining_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    result["mining_proximity_score"] = (
        np.exp(-distance / 10.0)
    )

    result["mining_proximity_score"] = (
        result["mining_proximity_score"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


def classify_mining_context(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Classify strength of mining-land context."""

    result = events.copy()

    evidence = _numeric(
        result,
        "mining_land_evidence",
    ).fillna(0.0)

    coverage = _numeric(
        result,
        "mining_coverage_score",
    ).fillna(0.0)

    proximity = _numeric(
        result,
        "mining_proximity_score",
    ).fillna(0.0)

    score = (
        0.40 * evidence
        + 0.30 * coverage
        + 0.30 * proximity
    ).clip(0.0, 1.0)

    result["mining_land_context_score"] = score

    result["mining_land_context_category"] = np.select(
        [
            score < 0.20,
            score < 0.50,
            score < 0.75,
            score >= 0.75,
        ],
        [
            "no_mining_context",
            "weak_mining_context",
            "moderate_mining_context",
            "strong_mining_context",
        ],
        default="unknown",
    )

    return result


def build_mining_land_features(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
    percentage_column: str = "mining_land_percentage",
    distance_column: str = "mining_land_distance_km",
) -> pd.DataFrame:
    """Build complete mining-land context features."""

    result = identify_mining_land(
        events,
        land_use_column=land_use_column,
    )

    result = calculate_mining_coverage(
        result,
        percentage_column=percentage_column,
    )

    result = calculate_mining_proximity(
        result,
        distance_column=distance_column,
    )

    result = classify_mining_context(result)

    return result


def mining_land_summary(
    events: pd.DataFrame,
) -> dict:
    """Return mining-land context statistics."""

    is_mining = (
        events["is_mining_land"]
        if "is_mining_land" in events.columns
        else pd.Series(False, index=events.index)
    )

    score = _numeric(
        events,
        "mining_land_context_score",
    )

    return {
        "event_count": int(len(events)),
        "mining_land_events": int(
            is_mining.fillna(False).sum()
        ),
        "non_mining_land_events": int(
            (~is_mining.fillna(False)).sum()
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
            events["mining_land_context_category"]
            .value_counts()
            .to_dict()
            if "mining_land_context_category" in events.columns
            else {}
        ),
    }