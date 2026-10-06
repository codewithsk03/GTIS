"""
Thermo-Guard
Group 2 - Context Intelligence
Flare Intelligence

Flare vs thermal-event differentiation.

This module creates explainable evidence features indicating whether
a thermal event is consistent with a known flare source.

It does NOT claim that an event is definitively a fire or flare.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Utility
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
# Flare proximity evidence
# ---------------------------------------------------------------------

def calculate_flare_proximity_evidence(
    events: pd.DataFrame,
    distance_column: str = "flare_distance_km",
) -> pd.DataFrame:
    """
    Create proximity evidence based on distance to a known flare.
    """

    result = events.copy()

    distance = _numeric(
        result,
        distance_column,
    )

    result["flare_proximity_evidence"] = np.select(
        [
            distance.isna(),
            distance <= 1.0,
            distance <= 5.0,
            distance <= 10.0,
            distance <= 25.0,
            distance > 25.0,
        ],
        [
            0.0,
            1.0,
            0.85,
            0.65,
            0.35,
            0.05,
        ],
        default=0.0,
    )

    return result


# ---------------------------------------------------------------------
# Known flare evidence
# ---------------------------------------------------------------------

def calculate_known_flare_evidence(
    events: pd.DataFrame,
    flare_id_column: str = "flare_id",
) -> pd.DataFrame:
    """Create evidence from known-flare association."""

    result = events.copy()

    if flare_id_column not in result.columns:
        result["known_flare_evidence"] = 0.0
        return result

    known = (
        result[flare_id_column]
        .notna()
        & ~result[flare_id_column]
        .astype(str)
        .str.lower()
        .isin(["", "nan", "none", "null"])
    )

    result["known_flare_evidence"] = (
        known.astype(float)
    )

    return result


# ---------------------------------------------------------------------
# Routine flare evidence
# ---------------------------------------------------------------------

def calculate_routine_flare_evidence(
    events: pd.DataFrame,
    routine_column: str = "is_routine_flare",
) -> pd.DataFrame:
    """Convert routine-flare classification into evidence."""

    result = events.copy()

    if routine_column not in result.columns:
        result["routine_flare_evidence"] = 0.0
        return result

    routine = result[routine_column]

    if routine.dtype == bool:
        routine_bool = routine.fillna(False)
    else:
        routine_bool = (
            routine.astype(str)
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                    "yes",
                    "routine",
                ]
            )
        )

    result["routine_flare_evidence"] = (
        routine_bool.astype(float)
    )

    return result


# ---------------------------------------------------------------------
# Persistent thermal evidence
# ---------------------------------------------------------------------

def calculate_persistence_contradiction(
    events: pd.DataFrame,
    persistence_column: str = "is_persistent_source",
) -> pd.DataFrame:
    """
    Persistent-source evidence.

    Persistence alone does not prove a flare or fire.
    """

    result = events.copy()

    if persistence_column not in result.columns:
        result["persistent_source_evidence"] = 0.0
        return result

    persistence = result[persistence_column]

    if persistence.dtype == bool:
        persistence_bool = persistence.fillna(False)
    else:
        persistence_bool = (
            persistence.astype(str)
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                    "yes",
                ]
            )
        )

    result["persistent_source_evidence"] = (
        persistence_bool.astype(float)
    )

    return result


# ---------------------------------------------------------------------
# Flare consistency score
# ---------------------------------------------------------------------

def calculate_flare_consistency_score(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine explainable flare-consistency evidence.

    Higher score means the thermal event is more consistent with
    a known/routine flare context.
    """

    result = events.copy()

    proximity = _numeric(
        result,
        "flare_proximity_evidence",
    ).fillna(0.0)

    known = _numeric(
        result,
        "known_flare_evidence",
    ).fillna(0.0)

    routine = _numeric(
        result,
        "routine_flare_evidence",
    ).fillna(0.0)

    persistent = _numeric(
        result,
        "persistent_source_evidence",
    ).fillna(0.0)

    result["flare_consistency_score"] = (
        0.45 * proximity
        + 0.30 * known
        + 0.15 * routine
        + 0.10 * persistent
    ).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Explainable classification
# ---------------------------------------------------------------------

def classify_flare_consistency(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Categorize flare consistency.

    Categories:
    - no_flare_evidence
    - weak_flare_consistency
    - moderate_flare_consistency
    - strong_flare_consistency
    """

    result = events.copy()

    score = _numeric(
        result,
        "flare_consistency_score",
    )

    result["flare_consistency_category"] = np.select(
        [
            score.isna(),
            score < 0.20,
            score < 0.50,
            score < 0.75,
            score >= 0.75,
        ],
        [
            "unknown",
            "no_flare_evidence",
            "weak_flare_consistency",
            "moderate_flare_consistency",
            "strong_flare_consistency",
        ],
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Fire-vs-flare evidence
# ---------------------------------------------------------------------

def calculate_fire_vs_flare_evidence(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create complementary fire-context evidence.

    This is an explainable heuristic feature, not the final
    fire classifier.
    """

    result = events.copy()

    flare_score = _numeric(
        result,
        "flare_consistency_score",
    ).fillna(0.0)

    result["fire_vs_flare_flare_score"] = (
        flare_score
    ).clip(0.0, 1.0)

    result["fire_vs_flare_fire_score"] = (
        1.0 - flare_score
    ).clip(0.0, 1.0)

    result["flare_likely_context"] = (
        flare_score >= 0.75
    )

    return result


# ---------------------------------------------------------------------
# Complete builder
# ---------------------------------------------------------------------

def build_flare_fire_differentiation_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Build complete flare-vs-fire evidence features."""

    result = calculate_flare_proximity_evidence(
        events
    )

    result = calculate_known_flare_evidence(
        result
    )

    result = calculate_routine_flare_evidence(
        result
    )

    result = calculate_persistence_contradiction(
        result
    )

    result = calculate_flare_consistency_score(
        result
    )

    result = classify_flare_consistency(
        result
    )

    result = calculate_fire_vs_flare_evidence(
        result
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def flare_fire_differentiation_summary(
    events: pd.DataFrame,
) -> dict:
    """Return summary statistics."""

    score = _numeric(
        events,
        "flare_consistency_score",
    )

    return {
        "event_count": int(len(events)),
        "mean_flare_consistency": (
            float(score.mean())
            if score.notna().any()
            else np.nan
        ),
        "strong_flare_consistency": int(
            (score >= 0.75).sum()
        ),
        "moderate_flare_consistency": int(
            ((score >= 0.50) & (score < 0.75)).sum()
        ),
        "weak_flare_consistency": int(
            ((score >= 0.20) & (score < 0.50)).sum()
        ),
        "no_flare_evidence": int(
            (score < 0.20).sum()
        ),
    }