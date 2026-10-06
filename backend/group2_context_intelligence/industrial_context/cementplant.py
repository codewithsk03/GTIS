"""
Thermo-Guard
Group 2: Context Intelligence
Industrial Context: Cement Plant Intelligence

Purpose
-------
Derive cement-plant-specific contextual features for thermal events.

This module provides contextual evidence only.
It does not confirm that a thermal event is a cement-plant fire.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_CEMENT_PLANT_TYPES = {
    "cement_plant",
    "cement_factory",
    "cement_mill",
    "cement_manufacturing",
    "cement_manufacturing_plant",
    "clinker_plant",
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
# Cement plant identification
# ---------------------------------------------------------------------

def identify_cement_plants(
    facilities: pd.DataFrame,
    facility_type_column: str = "facility_type",
) -> pd.DataFrame:
    """
    Identify cement plants from a facility dataset.
    """

    result = facilities.copy()

    if facility_type_column not in result.columns:
        raise ValueError(
            f"Required column '{facility_type_column}' not found."
        )

    normalized = result[facility_type_column].map(
        _normalize_text
    )

    result["is_cement_plant"] = normalized.isin(
        DEFAULT_CEMENT_PLANT_TYPES
    )

    result["cement_plant_type"] = np.where(
        result["is_cement_plant"],
        normalized,
        "not_cement_plant",
    )

    result["cement_plant_context"] = np.where(
        result["is_cement_plant"],
        "cement_production",
        "other_industrial",
    )

    return result


# ---------------------------------------------------------------------
# Cement production capacity
# ---------------------------------------------------------------------

def build_cement_capacity_features(
    facilities: pd.DataFrame,
    capacity_column: str = "capacity_tonnes_year",
) -> pd.DataFrame:
    """
    Normalize cement production capacity.

    Capacity is expected in tonnes per year.
    """

    result = facilities.copy()

    if capacity_column in result.columns:
        result["cement_capacity_tonnes_year"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["cement_capacity_tonnes_year"] = np.nan

    result["cement_capacity_available"] = (
        result["cement_capacity_tonnes_year"].notna()
        & (result["cement_capacity_tonnes_year"] > 0)
    )

    result["cement_capacity_band"] = "unknown"

    conditions = [
        result["cement_capacity_tonnes_year"].between(
            0,
            1_000_000,
            inclusive="right",
        ),
        result["cement_capacity_tonnes_year"].between(
            1_000_000,
            3_000_000,
            inclusive="right",
        ),
        result["cement_capacity_tonnes_year"].between(
            3_000_000,
            6_000_000,
            inclusive="right",
        ),
        result["cement_capacity_tonnes_year"] > 6_000_000,
    ]

    choices = [
        "small",
        "medium",
        "large",
        "very_large",
    ]

    result.loc[
        result["cement_capacity_tonnes_year"].notna(),
        "cement_capacity_band",
    ] = np.select(
        conditions,
        choices,
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Cement plant status
# ---------------------------------------------------------------------

def build_cement_status_features(
    facilities: pd.DataFrame,
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build cement plant operational-status indicators.
    """

    result = facilities.copy()

    if status_column in result.columns:
        result["cement_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["cement_status"] = "unknown"

    result["cement_operational"] = (
        result["cement_status"] == "operational"
    )

    result["cement_non_operational"] = (
        result["cement_status"].isin(
            {
                "under_construction",
                "planned",
                "temporarily_closed",
                "retired",
            }
        )
    )

    return result


# ---------------------------------------------------------------------
# Event-level cement plant context
# ---------------------------------------------------------------------

def build_cement_event_features(
    events: pd.DataFrame,
    facility_type_column: str = "facility_type",
    distance_column: str = "facility_distance_km",
    capacity_column: str = "capacity_tonnes_year",
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build cement-plant contextual features for thermal events.

    Expected columns where available:

    - event_id
    - facility_type
    - facility_distance_km
    - capacity_tonnes_year
    - facility_status
    """

    result = events.copy()

    if "event_id" not in result.columns:
        raise ValueError(
            "Required column 'event_id' not found."
        )

    # -------------------------------------------------------------
    # Cement plant identification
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

    result["is_cement_plant"] = normalized_type.isin(
        DEFAULT_CEMENT_PLANT_TYPES
    )

    # -------------------------------------------------------------
    # Distance
    # -------------------------------------------------------------

    if distance_column in result.columns:
        result["cement_plant_distance_km"] = pd.to_numeric(
            result[distance_column],
            errors="coerce",
        )
    else:
        result["cement_plant_distance_km"] = np.nan

    result["cement_plant_within_1km"] = (
        result["is_cement_plant"]
        & result["cement_plant_distance_km"].le(1)
    )

    result["cement_plant_within_5km"] = (
        result["is_cement_plant"]
        & result["cement_plant_distance_km"].le(5)
    )

    result["cement_plant_within_10km"] = (
        result["is_cement_plant"]
        & result["cement_plant_distance_km"].le(10)
    )

    result["cement_plant_within_25km"] = (
        result["is_cement_plant"]
        & result["cement_plant_distance_km"].le(25)
    )

    # -------------------------------------------------------------
    # Production capacity
    # -------------------------------------------------------------

    if capacity_column in result.columns:
        result["cement_capacity_tonnes_year"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["cement_capacity_tonnes_year"] = np.nan

    result["cement_capacity_available"] = (
        result["cement_capacity_tonnes_year"].notna()
        & (result["cement_capacity_tonnes_year"] > 0)
    )

    # -------------------------------------------------------------
    # Status
    # -------------------------------------------------------------

    if status_column in result.columns:
        result["cement_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["cement_status"] = "unknown"

    result["cement_operational"] = (
        result["cement_status"] == "operational"
    )

    # -------------------------------------------------------------
    # Proximity score
    # -------------------------------------------------------------

    result["cement_plant_proximity_score"] = np.where(
        result["is_cement_plant"]
        & result["cement_plant_distance_km"].notna(),
        np.exp(
            -result["cement_plant_distance_km"] / 10.0
        ),
        0.0,
    )

    # -------------------------------------------------------------
    # Context category
    # -------------------------------------------------------------

    result["cement_plant_context_category"] = np.select(
        [
            result["cement_plant_within_1km"],
            result["cement_plant_within_5km"],
            result["cement_plant_within_10km"],
            result["cement_plant_within_25km"],
            result["is_cement_plant"],
        ],
        [
            "very_close",
            "close",
            "nearby",
            "regional",
            "distant",
        ],
        default="no_cement_plant_context",
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def cement_plant_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Generate a compact cement-plant context summary.
    """

    if "event_id" in df.columns:
        event_count = int(
            df["event_id"].nunique()
        )
    else:
        event_count = int(len(df))

    is_cement = (
        df["is_cement_plant"].astype(bool)
        if "is_cement_plant" in df.columns
        else pd.Series(False, index=df.index)
    )

    within_10 = (
        df["cement_plant_within_10km"].astype(bool)
        if "cement_plant_within_10km" in df.columns
        else pd.Series(False, index=df.index)
    )

    capacity_available = (
        df["cement_capacity_available"].astype(bool)
        if "cement_capacity_available" in df.columns
        else pd.Series(False, index=df.index)
    )

    return {
        "event_count": event_count,
        "cement_plant_records": int(
            is_cement.sum()
        ),
        "events_with_cement_plant_within_10km": int(
            within_10.sum()
        ),
        "events_without_cement_plant_within_10km": int(
            (~within_10).sum()
        ),
        "capacity_available_records": int(
            capacity_available.sum()
        ),
    }


__all__ = [
    "identify_cement_plants",
    "build_cement_capacity_features",
    "build_cement_status_features",
    "build_cement_event_features",
    "cement_plant_summary",
]