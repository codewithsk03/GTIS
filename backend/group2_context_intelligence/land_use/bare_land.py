"""
Thermo-Guard
Group 2 - Context Intelligence
Land Use

Bare / barren land context features for thermal events.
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
# Bare-land identification
# ---------------------------------------------------------------------

def identify_bare_land(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
) -> pd.DataFrame:
    """Identify events associated with bare/barren land."""

    result = events.copy()

    if land_use_column not in result.columns:
        result["is_bare_land"] = False
        result["bare_land_evidence"] = 0.0
        return result

    land_use = (
        result[land_use_column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    bare_labels = {
        "bare",
        "bare_land",
        "barren",
        "barren_land",
        "exposed_soil",
        "exposed_ground",
        "wasteland",
        "desert",
        "sand",
        "sparse_vegetation",
        "rock",
        "rocky",
    }

    is_bare = land_use.isin(bare_labels)

    result["is_bare_land"] = is_bare

    result["bare_land_evidence"] = (
        is_bare.astype(float)
    )

    return result


# ---------------------------------------------------------------------
# Bare-land coverage
# ---------------------------------------------------------------------

def calculate_bare_land_coverage(
    events: pd.DataFrame,
    percentage_column: str = "bare_land_percentage",
) -> pd.DataFrame:
    """Normalize bare-land coverage percentage."""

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

    result["bare_land_percentage"] = percentage

    result["bare_land_coverage_score"] = (
        percentage / 100.0
    ).fillna(0.0).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Bare-land proximity
# ---------------------------------------------------------------------

def calculate_bare_land_proximity(
    events: pd.DataFrame,
    distance_column: str = "bare_land_distance_km",
) -> pd.DataFrame:
    """Create proximity features to bare land."""

    result = events.copy()

    distance = _numeric(
        result,
        distance_column,
    )

    result["bare_land_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["bare_land_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["bare_land_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    result["bare_land_proximity_score"] = (
        np.exp(
            -distance / 10.0
        )
    )

    result["bare_land_proximity_score"] = (
        result[
            "bare_land_proximity_score"
        ]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


# ---------------------------------------------------------------------
# Context classification
# ---------------------------------------------------------------------

def classify_bare_land_context(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Classify strength of bare-land context."""

    result = events.copy()

    evidence = _numeric(
        result,
        "bare_land_evidence",
    ).fillna(0.0)

    coverage = _numeric(
        result,
        "bare_land_coverage_score",
    ).fillna(0.0)

    proximity = _numeric(
        result,
        "bare_land_proximity_score",
    ).fillna(0.0)

    score = (
        0.40 * evidence
        + 0.30 * coverage
        + 0.30 * proximity
    ).clip(0.0, 1.0)

    result["bare_land_context_score"] = score

    result["bare_land_context_category"] = np.select(
        [
            score < 0.20,
            score < 0.50,
            score < 0.75,
            score >= 0.75,
        ],
        [
            "no_bare_land_context",
            "weak_bare_land_context",
            "moderate_bare_land_context",
            "strong_bare_land_context",
        ],
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Complete builder
# ---------------------------------------------------------------------

def build_bare_land_features(
    events: pd.DataFrame,
    land_use_column: str = "land_use",
    percentage_column: str = "bare_land_percentage",
    distance_column: str = "bare_land_distance_km",
) -> pd.DataFrame:
    """Build complete bare-land context features."""

    result = identify_bare_land(
        events,
        land_use_column=land_use_column,
    )

    result = calculate_bare_land_coverage(
        result,
        percentage_column=percentage_column,
    )

    result = calculate_bare_land_proximity(
        result,
        distance_column=distance_column,
    )

    result = classify_bare_land_context(
        result
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def bare_land_summary(
    events: pd.DataFrame,
) -> dict:
    """Return bare-land context statistics."""

    is_bare = (
        events["is_bare_land"]
        if "is_bare_land" in events.columns
        else pd.Series(
            False,
            index=events.index,
        )
    )

    score = _numeric(
        events,
        "bare_land_context_score",
    )

    return {
        "event_count": int(len(events)),
        "bare_land_events": int(
            is_bare.fillna(False).sum()
        ),
        "non_bare_land_events": int(
            (~is_bare.fillna(False)).sum()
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
                "bare_land_context_category"
            ]
            .value_counts()
            .to_dict()
            if "bare_land_context_category"
            in events.columns
            else {}
        ),
    }