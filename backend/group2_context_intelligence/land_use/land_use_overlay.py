"""
Thermo-Guard
Group 2 - Context Intelligence
Land Use

Land-use overlay and contextual feature aggregation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


LAND_USE_SCORE_COLUMNS = [
    "agricultural_context_score",
    "bare_land_context_score",
    "commercial_context_score",
    "forest_vegetation_context_score",
    "industrial_land_context_score",
    "mining_land_context_score",
    "urban_residential_context_score",
    "water_context_score",
]

LAND_USE_CATEGORY_COLUMNS = [
    "agricultural_context_category",
    "bare_land_context_category",
    "commercial_context_category",
    "forest_vegetation_context_category",
    "industrial_land_context_category",
    "mining_land_context_category",
    "urban_residential_context_category",
    "water_context_category",
]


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


def calculate_land_use_overlay_scores(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate individual land-use context scores.

    The highest contextual score is retained as the dominant
    land-use signal, while mean score represents overall
    land-use context intensity.
    """

    result = events.copy()

    available_scores = [
        column
        for column in LAND_USE_SCORE_COLUMNS
        if column in result.columns
    ]

    if not available_scores:
        result["dominant_land_use_score"] = 0.0
        result["mean_land_use_context_score"] = 0.0
        result["max_land_use_context_score"] = 0.0
        result["land_use_context_coverage"] = 0.0
        return result

    scores = result[available_scores].apply(
        pd.to_numeric,
        errors="coerce",
    )

    result["dominant_land_use_score"] = (
        scores.max(axis=1)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    result["mean_land_use_context_score"] = (
        scores.mean(axis=1)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    result["max_land_use_context_score"] = (
        result["dominant_land_use_score"]
    )

    result["land_use_context_coverage"] = (
        scores.notna().sum(axis=1)
        / len(available_scores)
    ).clip(0.0, 1.0)

    return result


def identify_dominant_land_use(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Identify the strongest land-use contextual signal."""

    result = events.copy()

    available_scores = [
        column
        for column in LAND_USE_SCORE_COLUMNS
        if column in result.columns
    ]

    if not available_scores:
        result["dominant_land_use_type"] = "unknown"
        return result

    scores = result[available_scores].apply(
        pd.to_numeric,
        errors="coerce",
    )

    scores = scores.fillna(-1.0)

    dominant_column = scores.idxmax(axis=1)

    mapping = {
        "agricultural_context_score": "agricultural",
        "bare_land_context_score": "bare_land",
        "commercial_context_score": "commercial",
        "forest_vegetation_context_score": "forest_vegetation",
        "industrial_land_context_score": "industrial",
        "mining_land_context_score": "mining",
        "urban_residential_context_score": "urban_residential",
        "water_context_score": "water",
    }

    result["dominant_land_use_type"] = (
        dominant_column
        .map(mapping)
        .fillna("unknown")
    )

    no_context = (
        result["dominant_land_use_score"] <= 0.0
    )

    result.loc[
        no_context,
        "dominant_land_use_type"
    ] = "unknown"

    return result


def calculate_land_use_context_score(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate overall land-use context score.

    The dominant signal receives greater weight because a
    strong land-use association is more informative than a
    simple average across unrelated classes.
    """

    result = events.copy()

    dominant = _numeric(
        result,
        "dominant_land_use_score",
    ).fillna(0.0)

    mean_score = _numeric(
        result,
        "mean_land_use_context_score",
    ).fillna(0.0)

    coverage = _numeric(
        result,
        "land_use_context_coverage",
    ).fillna(0.0)

    overall = (
        0.60 * dominant
        + 0.25 * mean_score
        + 0.15 * coverage
    ).clip(0.0, 1.0)

    result["overall_land_use_context_score"] = overall

    result["overall_land_use_context_category"] = np.select(
        [
            overall < 0.20,
            overall < 0.50,
            overall < 0.75,
            overall >= 0.75,
        ],
        [
            "low_land_use_context",
            "moderate_land_use_context",
            "high_land_use_context",
            "very_high_land_use_context",
        ],
        default="unknown",
    )

    return result


def build_land_use_overlay(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Build the complete land-use overlay."""

    result = calculate_land_use_overlay_scores(
        events
    )

    result = identify_dominant_land_use(
        result
    )

    result = calculate_land_use_context_score(
        result
    )

    return result


def land_use_overlay_summary(
    events: pd.DataFrame,
) -> dict:
    """Return land-use overlay statistics."""

    score = _numeric(
        events,
        "overall_land_use_context_score",
    )

    dominant = (
        events["dominant_land_use_type"]
        .value_counts()
        .to_dict()
        if "dominant_land_use_type" in events.columns
        else {}
    )

    return {
        "event_count": int(len(events)),
        "mean_overall_score": (
            float(score.mean())
            if score.notna().any()
            else np.nan
        ),
        "max_overall_score": (
            float(score.max())
            if score.notna().any()
            else np.nan
        ),
        "dominant_land_use": dominant,
        "categories": (
            events[
                "overall_land_use_context_category"
            ]
            .value_counts()
            .to_dict()
            if "overall_land_use_context_category"
            in events.columns
            else {}
        ),
    }