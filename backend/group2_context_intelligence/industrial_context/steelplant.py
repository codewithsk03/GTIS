"""
Thermo-Guard
Group 2: Context Intelligence
Industrial Context: Steel Plant Intelligence

Purpose
-------
Derive steel-plant-specific contextual features for thermal events.

This module provides contextual evidence only.
It does not confirm that a thermal event is a steel-plant fire.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_STEEL_PLANT_TYPES = {
    "steel_plant",
    "steel_mill",
    "integrated_steel_plant",
    "iron_steel_plant",
    "iron_and_steel",
    "steel_factory",
}


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def _normalize_text(value: object) -> str:
    """Normalize text values for matching."""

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
# Steel plant identification
# ---------------------------------------------------------------------

def identify_steel_plants(
    facilities: pd.DataFrame,
    facility_type_column: str = "facility_type",
) -> pd.DataFrame:
    """
    Identify steel plants from a facility dataset.
    """

    result = facilities.copy()

    if facility_type_column not in result.columns:
        raise ValueError(
            f"Required column '{facility_type_column}' not found."
        )

    normalized = result[facility_type_column].map(
        _normalize_text
    )

    result["is_steel_plant"] = normalized.isin(
        DEFAULT_STEEL_PLANT_TYPES
    )

    result["steel_plant_type"] = np.where(
        result["is_steel_plant"],
        normalized,
        "not_steel_plant",
    )

    result["steel_plant_context"] = np.where(
        result["is_steel_plant"],
        "steel_production",
        "other_industrial",
    )

    return result


# ---------------------------------------------------------------------
# Steel production capacity
# ---------------------------------------------------------------------

def build_steel_capacity_features(
    facilities: pd.DataFrame,
    capacity_column: str = "capacity_tonnes_year",
) -> pd.DataFrame:
    """
    Normalize steel production capacity.

    Capacity is expected in tonnes per year.
    """

    result = facilities.copy()

    if capacity_column in result.columns:
        result["steel_capacity_tonnes_year"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["steel_capacity_tonnes_year"] = np.nan

    result["steel_capacity_available"] = (
        result["steel_capacity_tonnes_year"].notna()
        & (result["steel_capacity_tonnes_year"] > 0)
    )

    result["steel_capacity_band"] = "unknown"

    conditions = [
        result["steel_capacity_tonnes_year"].between(
            0,
            1_000_000,
            inclusive="right",
        ),
        result["steel_capacity_tonnes_year"].between(
            1_000_000,
            5_000_000,
            inclusive="right",
        ),
        result["steel_capacity_tonnes_year"].between(
            5_000_000,
            10_000_000,
            inclusive="right",
        ),
        result["steel_capacity_tonnes_year"] > 10_000_000,
    ]

    choices = [
        "small",
        "medium",
        "large",
        "very_large",
    ]

    result.loc[
        result["steel_capacity_tonnes_year"].notna(),
        "steel_capacity_band",
    ] = np.select(
        conditions,
        choices,
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Steel plant status
# ---------------------------------------------------------------------

def build_steel_status_features(
    facilities: pd.DataFrame,
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build steel plant operational-status indicators.
    """

    result = facilities.copy()

    if status_column in result.columns:
        result["steel_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["steel_status"] = "unknown"

    result["steel_operational"] = (
        result["steel_status"] == "operational"
    )

    result["steel_non_operational"] = (
        result["steel_status"].isin(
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
# Event-level steel plant context
# ---------------------------------------------------------------------

def build_steel_event_features(
    events: pd.DataFrame,
    facility_type_column: str = "facility_type",
    distance_column: str = "facility_distance_km",
    capacity_column: str = "capacity_tonnes_year",
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build steel-plant contextual features for thermal events.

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
    # Steel plant identification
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

    result["is_steel_plant"] = normalized_type.isin(
        DEFAULT_STEEL_PLANT_TYPES
    )

    # -------------------------------------------------------------
    # Distance
    # -------------------------------------------------------------

    if distance_column in result.columns:
        result["steel_plant_distance_km"] = pd.to_numeric(
            result[distance_column],
            errors="coerce",
        )
    else:
        result["steel_plant_distance_km"] = np.nan

    result["steel_plant_within_1km"] = (
        result["is_steel_plant"]
        & result["steel_plant_distance_km"].le(1)
    )

    result["steel_plant_within_5km"] = (
        result["is_steel_plant"]
        & result["steel_plant_distance_km"].le(5)
    )

    result["steel_plant_within_10km"] = (
        result["is_steel_plant"]
        & result["steel_plant_distance_km"].le(10)
    )

    result["steel_plant_within_25km"] = (
        result["is_steel_plant"]
        & result["steel_plant_distance_km"].le(25)
    )

    # -------------------------------------------------------------
    # Production capacity
    # -------------------------------------------------------------

    if capacity_column in result.columns:
        result["steel_capacity_tonnes_year"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["steel_capacity_tonnes_year"] = np.nan

    result["steel_capacity_available"] = (
        result["steel_capacity_tonnes_year"].notna()
        & (result["steel_capacity_tonnes_year"] > 0)
    )

    # -------------------------------------------------------------
    # Status
    # -------------------------------------------------------------

    if status_column in result.columns:
        result["steel_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["steel_status"] = "unknown"

    result["steel_operational"] = (
        result["steel_status"] == "operational"
    )

    # -------------------------------------------------------------
    # Proximity score
    # -------------------------------------------------------------

    result["steel_plant_proximity_score"] = np.where(
        result["is_steel_plant"]
        & result["steel_plant_distance_km"].notna(),
        np.exp(
            -result["steel_plant_distance_km"] / 10.0
        ),
        0.0,
    )

    # -------------------------------------------------------------
    # Context category
    # -------------------------------------------------------------

    result["steel_plant_context_category"] = np.select(
        [
            result["steel_plant_within_1km"],
            result["steel_plant_within_5km"],
            result["steel_plant_within_10km"],
            result["steel_plant_within_25km"],
            result["is_steel_plant"],
        ],
        [
            "very_close",
            "close",
            "nearby",
            "regional",
            "distant",
        ],
        default="no_steel_plant_context",
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def steel_plant_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Generate a compact steel-plant context summary.
    """

    if "event_id" in df.columns:
        event_count = int(
            df["event_id"].nunique()
        )
    else:
        event_count = int(len(df))

    is_steel = (
        df["is_steel_plant"].astype(bool)
        if "is_steel_plant" in df.columns
        else pd.Series(False, index=df.index)
    )

    within_10 = (
        df["steel_plant_within_10km"].astype(bool)
        if "steel_plant_within_10km" in df.columns
        else pd.Series(False, index=df.index)
    )

    capacity_available = (
        df["steel_capacity_available"].astype(bool)
        if "steel_capacity_available" in df.columns
        else pd.Series(False, index=df.index)
    )

    return {
        "event_count": event_count,
        "steel_plant_records": int(
            is_steel.sum()
        ),
        "events_with_steel_plant_within_10km": int(
            within_10.sum()
        ),
        "events_without_steel_plant_within_10km": int(
            (~within_10).sum()
        ),
        "capacity_available_records": int(
            capacity_available.sum()
        ),
    }


__all__ = [
    "identify_steel_plants",
    "build_steel_capacity_features",
    "build_steel_status_features",
    "build_steel_event_features",
    "steel_plant_summary",
]