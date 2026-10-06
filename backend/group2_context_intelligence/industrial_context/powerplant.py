"""
Thermo-Guard
Group 2: Context Intelligence
Industrial Context: Power Plant Intelligence

Purpose
-------
Derive power-plant-specific contextual features for thermal events.

This module does NOT determine whether an event is a confirmed fire.
It only identifies and characterizes nearby power-plant context.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_POWER_PLANT_TYPES = {
    "power_plant",
    "thermal_power_plant",
    "coal_power_plant",
    "gas_power_plant",
    "oil_power_plant",
    "nuclear_power_plant",
    "hydro_power_plant",
    "biomass_power_plant",
    "solar_power_plant",
    "other_power_plant",
}


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def _normalize_text(value: object) -> str:
    """Normalize a text value for matching."""
    if value is None or pd.isna(value):
        return ""

    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def _first_existing_column(
    df: pd.DataFrame,
    candidates: Iterable[str],
) -> Optional[str]:
    """Return the first candidate column present in the dataframe."""
    for column in candidates:
        if column in df.columns:
            return column

    return None


# ---------------------------------------------------------------------
# Power plant identification
# ---------------------------------------------------------------------

def identify_power_plants(
    facilities: pd.DataFrame,
    facility_type_column: str = "facility_type",
) -> pd.DataFrame:
    """
    Identify power plants from a facility dataset.

    Parameters
    ----------
    facilities:
        Facility dataframe.

    facility_type_column:
        Column containing normalized facility type.

    Returns
    -------
    pd.DataFrame
        Copy of the input dataframe with power-plant indicators.
    """

    result = facilities.copy()

    if facility_type_column not in result.columns:
        raise ValueError(
            f"Required column '{facility_type_column}' not found."
        )

    normalized = result[facility_type_column].map(_normalize_text)

    result["is_power_plant"] = normalized.isin(
        DEFAULT_POWER_PLANT_TYPES
    )

    result["power_plant_type"] = np.where(
        result["is_power_plant"],
        normalized,
        "not_power_plant",
    )

    result["power_plant_context"] = np.where(
        result["is_power_plant"],
        "power_generation",
        "other_industrial",
    )

    return result


# ---------------------------------------------------------------------
# Power plant capacity features
# ---------------------------------------------------------------------

def build_power_capacity_features(
    facilities: pd.DataFrame,
    capacity_mw_column: str = "capacity_mw",
) -> pd.DataFrame:
    """
    Create normalized power-capacity features.

    Capacity is expected in MW.
    """

    result = facilities.copy()

    if capacity_mw_column not in result.columns:
        result["power_capacity_mw"] = np.nan
    else:
        result["power_capacity_mw"] = pd.to_numeric(
            result[capacity_mw_column],
            errors="coerce",
        )

    result["power_capacity_available"] = (
        result["power_capacity_mw"].notna()
        & (result["power_capacity_mw"] > 0)
    )

    result["power_capacity_band"] = "unknown"

    conditions = [
        result["power_capacity_mw"].between(
            0,
            100,
            inclusive="right",
        ),
        result["power_capacity_mw"].between(
            100,
            500,
            inclusive="right",
        ),
        result["power_capacity_mw"].between(
            500,
            1000,
            inclusive="right",
        ),
        result["power_capacity_mw"] > 1000,
    ]

    choices = [
        "small",
        "medium",
        "large",
        "very_large",
    ]

    result.loc[
        result["power_capacity_mw"].notna(),
        "power_capacity_band",
    ] = np.select(
        conditions,
        choices,
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Power plant status
# ---------------------------------------------------------------------

def build_power_status_features(
    facilities: pd.DataFrame,
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Derive operational status indicators for power plants.
    """

    result = facilities.copy()

    if status_column not in result.columns:
        result["power_status"] = "unknown"
    else:
        result["power_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )

    result["power_operational"] = (
        result["power_status"] == "operational"
    )

    result["power_non_operational"] = (
        result["power_status"].isin(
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
# Event-level power plant context
# ---------------------------------------------------------------------

def build_power_event_features(
    events: pd.DataFrame,
    facility_type_column: str = "facility_type",
    distance_column: str = "facility_distance_km",
    capacity_column: str = "capacity_mw",
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build event-level power-plant contextual features.

    Expected input
    --------------
    Event/facility relationship dataframe containing, where available:

    - event_id
    - facility_type
    - facility_distance_km
    - capacity_mw
    - facility_status

    Returns
    -------
    pd.DataFrame
        Event-level power-plant context.
    """

    result = events.copy()

    if "event_id" not in result.columns:
        raise ValueError(
            "Required column 'event_id' not found."
        )

    # Normalize facility type
    if facility_type_column in result.columns:
        normalized_type = result[facility_type_column].map(
            _normalize_text
        )
    else:
        normalized_type = pd.Series(
            "unknown",
            index=result.index,
        )

    result["is_power_plant"] = normalized_type.isin(
        DEFAULT_POWER_PLANT_TYPES
    )

    # Distance
    if distance_column in result.columns:
        result["power_plant_distance_km"] = pd.to_numeric(
            result[distance_column],
            errors="coerce",
        )
    else:
        result["power_plant_distance_km"] = np.nan

    result["power_plant_within_1km"] = (
        result["is_power_plant"]
        & result["power_plant_distance_km"].le(1)
    )

    result["power_plant_within_5km"] = (
        result["is_power_plant"]
        & result["power_plant_distance_km"].le(5)
    )

    result["power_plant_within_10km"] = (
        result["is_power_plant"]
        & result["power_plant_distance_km"].le(10)
    )

    result["power_plant_within_25km"] = (
        result["is_power_plant"]
        & result["power_plant_distance_km"].le(25)
    )

    # Capacity
    if capacity_column in result.columns:
        result["power_capacity_mw"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["power_capacity_mw"] = np.nan

    result["power_capacity_available"] = (
        result["power_capacity_mw"].notna()
        & (result["power_capacity_mw"] > 0)
    )

    # Status
    if status_column in result.columns:
        result["power_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["power_status"] = "unknown"

    result["power_operational"] = (
        result["power_status"] == "operational"
    )

    # Proximity score
    result["power_plant_proximity_score"] = np.where(
        result["is_power_plant"]
        & result["power_plant_distance_km"].notna(),
        np.exp(
            -result["power_plant_distance_km"] / 10.0
        ),
        0.0,
    )

    # Context category
    result["power_plant_context_category"] = np.select(
        [
            result["power_plant_within_1km"],
            result["power_plant_within_5km"],
            result["power_plant_within_10km"],
            result["power_plant_within_25km"],
            result["is_power_plant"],
        ],
        [
            "very_close",
            "close",
            "nearby",
            "regional",
            "distant",
        ],
        default="no_power_plant_context",
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def power_plant_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Generate a compact validation/diagnostic summary.
    """

    if "event_id" in df.columns:
        event_count = int(df["event_id"].nunique())
    else:
        event_count = int(len(df))

    is_power = (
        df["is_power_plant"].astype(bool)
        if "is_power_plant" in df.columns
        else pd.Series(False, index=df.index)
    )

    within_10 = (
        df["power_plant_within_10km"].astype(bool)
        if "power_plant_within_10km" in df.columns
        else pd.Series(False, index=df.index)
    )

    capacity_available = (
        df["power_capacity_available"].astype(bool)
        if "power_capacity_available" in df.columns
        else pd.Series(False, index=df.index)
    )

    return {
        "event_count": event_count,
        "power_plant_records": int(is_power.sum()),
        "events_with_power_plant_within_10km": int(
            within_10.sum()
        ),
        "events_without_power_plant_within_10km": int(
            (~within_10).sum()
        ),
        "capacity_available_records": int(
            capacity_available.sum()
        ),
    }


__all__ = [
    "identify_power_plants",
    "build_power_capacity_features",
    "build_power_status_features",
    "build_power_event_features",
    "power_plant_summary",
]