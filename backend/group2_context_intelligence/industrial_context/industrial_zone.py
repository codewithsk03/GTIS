"""
Thermo-Guard
Group 2: Context Intelligence
Industrial Context: Industrial Zone Intelligence

Purpose
-------
Derive industrial-zone contextual features for thermal events.

This module provides contextual evidence only.
It does not confirm that a thermal event is an industrial fire.
"""

from __future__ import annotations
from unittest import result

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

INDUSTRIAL_FACILITY_TYPES = {
    "power_plant",
    "refinery",
    "steel_plant",
    "cement_plant",
    "mine",
    "gas_facility",
    "lng_terminal",
    "industrial_zone",
}


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def _normalize_text(value: object) -> str:
    """Normalize text values for consistent matching."""

    if value is None or pd.isna(value):
        return ""

    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


# ---------------------------------------------------------------------
# Industrial facility identification
# ---------------------------------------------------------------------

def identify_industrial_facilities(
    facilities: pd.DataFrame,
    facility_type_column: str = "facility_type",
) -> pd.DataFrame:
    """
    Identify facilities belonging to broad industrial categories.
    """

    result = facilities.copy()

    if facility_type_column not in result.columns:
        raise ValueError(
            f"Required column '{facility_type_column}' not found."
        )

    normalized = result[facility_type_column].map(
        _normalize_text
    )

    result["is_industrial_facility"] = normalized.isin(
        INDUSTRIAL_FACILITY_TYPES
    )

    result["industrial_facility_type"] = np.where(
        result["is_industrial_facility"],
        normalized,
        "non_industrial",
    )

    return result


# ---------------------------------------------------------------------
# Industrial zone indicators
# ---------------------------------------------------------------------

def build_industrial_zone_features(
    df: pd.DataFrame,
    facility_type_column: str = "facility_type",
    distance_column: str = "facility_distance_km",
) -> pd.DataFrame:
    """
    Build event-level industrial-zone contextual features.

    The input can contain event/facility relationship records.
    """

    result = df.copy()

    if "event_id" not in result.columns:
        raise ValueError(
            "Required column 'event_id' not found."
        )

    # -------------------------------------------------------------
    # Facility type
    # -------------------------------------------------------------

    if facility_type_column in result.columns:
        normalized_type = result[
            facility_type_column
        ].map(_normalize_text)
    else:
        normalized_type = pd.Series(
            "unknown",
            index=result.index,
        )

    result["is_industrial_facility"] = normalized_type.isin(
        INDUSTRIAL_FACILITY_TYPES
    )

    result["industrial_facility_type"] = np.where(
        result["is_industrial_facility"],
        normalized_type,
        "non_industrial",
    )

    # -------------------------------------------------------------
    # Distance
    # -------------------------------------------------------------

    if distance_column in result.columns:
        result["industrial_distance_km"] = pd.to_numeric(
            result[distance_column],
            errors="coerce",
        )
    else:
        result["industrial_distance_km"] = np.nan

    result["industrial_within_1km"] = (
        result["is_industrial_facility"]
        & result["industrial_distance_km"].le(1)
    )

    result["industrial_within_5km"] = (
        result["is_industrial_facility"]
        & result["industrial_distance_km"].le(5)
    )

    result["industrial_within_10km"] = (
        result["is_industrial_facility"]
        & result["industrial_distance_km"].le(10)
    )

    result["industrial_within_25km"] = (
        result["is_industrial_facility"]
        & result["industrial_distance_km"].le(25)
    )

    # -------------------------------------------------------------
    # Proximity
    # -------------------------------------------------------------

    result["industrial_proximity_score"] = np.where(
        result["is_industrial_facility"]
        & result["industrial_distance_km"].notna(),
        np.exp(
            -result["industrial_distance_km"] / 10.0
        ),
        0.0,
    )

    # -------------------------------------------------------------
    # Industrial context category
    # -------------------------------------------------------------

    result["industrial_zone_context"] = np.select(
        [
            result["industrial_within_1km"],
            result["industrial_within_5km"],
            result["industrial_within_10km"],
            result["industrial_within_25km"],
            result["is_industrial_facility"],
        ],
        [
            "industrial_core",
            "industrial_cluster",
            "industrial_nearby",
            "industrial_regional",
            "industrial_distant",
        ],
        default="no_industrial_context",
    )

    return result


# ---------------------------------------------------------------------
# Facility-type diversity
# ---------------------------------------------------------------------

def calculate_industrial_type_diversity(
    df: pd.DataFrame,
    event_column: str = "event_id",
    facility_type_column: str = "facility_type",
) -> pd.DataFrame:
    """
    Calculate the number of distinct industrial facility types
    associated with each event.
    """

    if event_column not in df.columns:
        raise ValueError(
            f"Required column '{event_column}' not found."
        )

    result = df.copy()

    if facility_type_column not in result.columns:
        result["industrial_type_diversity"] = 0
        return result

    temp = result.copy()

    temp["_normalized_type"] = temp[
        facility_type_column
    ].map(_normalize_text)

    temp.loc[
        ~temp["_normalized_type"].isin(
            INDUSTRIAL_FACILITY_TYPES
        ),
        "_normalized_type",
    ] = np.nan

    diversity = (
        temp.groupby(event_column)["_normalized_type"]
        .nunique()
        .rename("industrial_type_diversity")
    )

    result = result.drop(
        columns=["industrial_type_diversity"],
        errors="ignore",
    )

    result = result.merge(
        diversity,
        left_on=event_column,
        right_index=True,
        how="left",
    )

    result["industrial_type_diversity"] = (
        result["industrial_type_diversity"]
        .fillna(0)
        .astype(int)
    )

    return result


# ---------------------------------------------------------------------
# Industrial zone density category
# ---------------------------------------------------------------------

def classify_industrial_zone_density(
    df: pd.DataFrame,
    facility_count_column: str = "facility_count_within_10km",
) -> pd.DataFrame:
    """
    Classify industrial-zone density using facility counts.

    Categories:
        0       -> isolated
        1       -> low_density
        2-4     -> moderate_density
        5-9     -> high_density
        >=10    -> very_high_density
    """

    result = df.copy()

    if facility_count_column not in result.columns:
        result["industrial_zone_density"] = "unknown"
        return result

    count = pd.to_numeric(
        result[facility_count_column],
        errors="coerce",
    )

    result["industrial_zone_density"] = np.select(
        [
            count == 0,
            count == 1,
            count.between(2, 4),
            count.between(5, 9),
            count >= 10,
        ],
        [
            "isolated",
            "low_density",
            "moderate_density",
            "high_density",
            "very_high_density",
        ],
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Event-level industrial zone features
# ---------------------------------------------------------------------

def build_industrial_event_features(
    events: pd.DataFrame,
    facility_type_column: str = "facility_type",
    distance_column: str = "facility_distance_km",
    facility_count_column: str = "facility_count_within_10km",
) -> pd.DataFrame:
    """
    Build complete industrial-zone features for thermal events.
    """

    result = build_industrial_zone_features(
        events,
        facility_type_column=facility_type_column,
        distance_column=distance_column,
    )

    # -------------------------------------------------------------
    # Optional facility density
    # -------------------------------------------------------------

    if facility_count_column in result.columns:
        result["industrial_facilities_within_10km"] = (
            pd.to_numeric(
                result[facility_count_column],
                errors="coerce",
            )
            .fillna(0)
        )
    else:
        result["industrial_facilities_within_10km"] = 0

    result["industrial_facilities_present"] = (
        result["industrial_facilities_within_10km"] > 0
    )

    # -------------------------------------------------------------
    # Density category
    # -------------------------------------------------------------

    density_counts = pd.to_numeric(
    result["industrial_facilities_within_10km"],
    errors="coerce",
).fillna(0)

    result["industrial_zone_density"] = np.select(
    [
        density_counts == 0,
        density_counts == 1,
        density_counts.between(2, 4),
        density_counts.between(5, 9),
        density_counts >= 10,
    ],
    [
        "isolated",
        "low_density",
        "moderate_density",
        "high_density",
        "very_high_density",
    ],
    default="unknown",
)

    # -------------------------------------------------------------
    # Overall context score
    # -------------------------------------------------------------

    density_score = np.select(
        [
            result["industrial_zone_density"]
            == "very_high_density",
            result["industrial_zone_density"]
            == "high_density",
            result["industrial_zone_density"]
            == "moderate_density",
            result["industrial_zone_density"]
            == "low_density",
        ],
        [
            1.0,
            0.8,
            0.6,
            0.3,
        ],
        default=0.0,
    )

    result["industrial_zone_context_score"] = (
        0.6 * result["industrial_proximity_score"]
        + 0.4 * density_score
    )

    result["industrial_zone_context_score"] = np.clip(
        result["industrial_zone_context_score"],
        0.0,
        1.0,
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def industrial_zone_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Generate a compact industrial-zone summary.
    """

    if "event_id" in df.columns:
        event_count = int(
            df["event_id"].nunique()
        )
    else:
        event_count = int(len(df))

    industrial_records = (
        int(df["is_industrial_facility"].sum())
        if "is_industrial_facility" in df.columns
        else 0
    )

    within_10 = (
        int(df["industrial_within_10km"].sum())
        if "industrial_within_10km" in df.columns
        else 0
    )

    context_score = (
        pd.to_numeric(
            df["industrial_zone_context_score"],
            errors="coerce",
        )
        if "industrial_zone_context_score" in df.columns
        else pd.Series(dtype=float)
    )

    return {
        "event_count": event_count,
        "industrial_records": industrial_records,
        "events_with_industrial_facility_within_10km": within_10,
        "events_without_industrial_facility_within_10km": (
            event_count - within_10
        ),
        "mean_industrial_context_score": (
            float(context_score.mean())
            if len(context_score) > 0
            else 0.0
        ),
    }


__all__ = [
    "identify_industrial_facilities",
    "build_industrial_zone_features",
    "calculate_industrial_type_diversity",
    "classify_industrial_zone_density",
    "build_industrial_event_features",
    "industrial_zone_summary",
]