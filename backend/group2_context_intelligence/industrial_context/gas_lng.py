"""
Thermo-Guard
Group 2: Context Intelligence
Industrial Context: Gas & LNG Intelligence

Purpose
-------
Derive gas-facility and LNG-terminal contextual features for
thermal events.

This module provides contextual evidence only.
It does not confirm that a thermal event is a gas/LNG fire or leak.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_GAS_TYPES = {
    "gas_facility",
    "gas_processing",
    "gas_processing_plant",
    "gas_terminal",
    "gas_storage",
    "gas_pipeline",
    "natural_gas_facility",
    "lng_terminal",
    "lng_facility",
    "lng_storage",
    "lng_regasification",
    "lng_export_terminal",
    "lng_import_terminal",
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
# Gas / LNG identification
# ---------------------------------------------------------------------

def identify_gas_lng_facilities(
    facilities: pd.DataFrame,
    facility_type_column: str = "facility_type",
) -> pd.DataFrame:
    """
    Identify gas and LNG facilities.
    """

    result = facilities.copy()

    if facility_type_column not in result.columns:
        raise ValueError(
            f"Required column '{facility_type_column}' not found."
        )

    normalized = result[facility_type_column].map(
        _normalize_text
    )

    result["is_gas_lng_facility"] = normalized.isin(
        DEFAULT_GAS_TYPES
    )

    result["gas_lng_type"] = np.where(
        result["is_gas_lng_facility"],
        normalized,
        "not_gas_lng",
    )

    result["is_lng_facility"] = normalized.str.contains(
        "lng",
        na=False,
    ) & result["is_gas_lng_facility"]

    result["is_gas_facility"] = (
        result["is_gas_lng_facility"]
        & ~result["is_lng_facility"]
    )

    result["gas_lng_context"] = np.select(
        [
            result["is_lng_facility"],
            result["is_gas_facility"],
        ],
        [
            "lng_infrastructure",
            "gas_infrastructure",
        ],
        default="other_industrial",
    )

    return result


# ---------------------------------------------------------------------
# Gas / LNG capacity
# ---------------------------------------------------------------------

def build_gas_lng_capacity_features(
    facilities: pd.DataFrame,
    capacity_column: str = "capacity_million_tonnes_year",
) -> pd.DataFrame:
    """
    Normalize LNG/gas capacity.

    Capacity is expected in million tonnes per year where applicable.
    """

    result = facilities.copy()

    if capacity_column in result.columns:
        result["gas_lng_capacity_mta"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["gas_lng_capacity_mta"] = np.nan

    result["gas_lng_capacity_available"] = (
        result["gas_lng_capacity_mta"].notna()
        & (result["gas_lng_capacity_mta"] > 0)
    )

    result["gas_lng_capacity_band"] = np.select(
        [
            result["gas_lng_capacity_mta"].between(
                0,
                5,
                inclusive="right",
            ),
            result["gas_lng_capacity_mta"].between(
                5,
                10,
                inclusive="right",
            ),
            result["gas_lng_capacity_mta"].between(
                10,
                20,
                inclusive="right",
            ),
            result["gas_lng_capacity_mta"] > 20,
        ],
        [
            "small",
            "medium",
            "large",
            "very_large",
        ],
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Gas / LNG status
# ---------------------------------------------------------------------

def build_gas_lng_status_features(
    facilities: pd.DataFrame,
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build gas/LNG operational-status indicators.
    """

    result = facilities.copy()

    if status_column in result.columns:
        result["gas_lng_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["gas_lng_status"] = "unknown"

    result["gas_lng_operational"] = (
        result["gas_lng_status"] == "operational"
    )

    result["gas_lng_non_operational"] = (
        result["gas_lng_status"].isin(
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
# Event-level gas / LNG context
# ---------------------------------------------------------------------

def build_gas_lng_event_features(
    events: pd.DataFrame,
    facility_type_column: str = "facility_type",
    distance_column: str = "facility_distance_km",
    capacity_column: str = "capacity_million_tonnes_year",
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build gas/LNG contextual features for thermal events.

    Expected columns where available:

    - event_id
    - facility_type
    - facility_distance_km
    - capacity_million_tonnes_year
    - facility_status
    """

    result = events.copy()

    if "event_id" not in result.columns:
        raise ValueError(
            "Required column 'event_id' not found."
        )

    # -------------------------------------------------------------
    # Identification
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

    result["is_gas_lng_facility"] = normalized_type.isin(
        DEFAULT_GAS_TYPES
    )

    result["gas_lng_type"] = np.where(
        result["is_gas_lng_facility"],
        normalized_type,
        "not_gas_lng",
    )

    result["is_lng_facility"] = (
        normalized_type.str.contains(
            "lng",
            na=False,
        )
        & result["is_gas_lng_facility"]
    )

    result["is_gas_facility"] = (
        result["is_gas_lng_facility"]
        & ~result["is_lng_facility"]
    )

    # -------------------------------------------------------------
    # Distance
    # -------------------------------------------------------------

    if distance_column in result.columns:
        result["gas_lng_distance_km"] = pd.to_numeric(
            result[distance_column],
            errors="coerce",
        )
    else:
        result["gas_lng_distance_km"] = np.nan

    result["gas_lng_within_1km"] = (
        result["is_gas_lng_facility"]
        & result["gas_lng_distance_km"].le(1)
    )

    result["gas_lng_within_5km"] = (
        result["is_gas_lng_facility"]
        & result["gas_lng_distance_km"].le(5)
    )

    result["gas_lng_within_10km"] = (
        result["is_gas_lng_facility"]
        & result["gas_lng_distance_km"].le(10)
    )

    result["gas_lng_within_25km"] = (
        result["is_gas_lng_facility"]
        & result["gas_lng_distance_km"].le(25)
    )

    # -------------------------------------------------------------
    # Capacity
    # -------------------------------------------------------------

    if capacity_column in result.columns:
        result["gas_lng_capacity_mta"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["gas_lng_capacity_mta"] = np.nan

    result["gas_lng_capacity_available"] = (
        result["gas_lng_capacity_mta"].notna()
        & (result["gas_lng_capacity_mta"] > 0)
    )

    result["gas_lng_capacity_band"] = np.select(
        [
            result["gas_lng_capacity_mta"].between(
                0,
                5,
                inclusive="right",
            ),
            result["gas_lng_capacity_mta"].between(
                5,
                10,
                inclusive="right",
            ),
            result["gas_lng_capacity_mta"].between(
                10,
                20,
                inclusive="right",
            ),
            result["gas_lng_capacity_mta"] > 20,
        ],
        [
            "small",
            "medium",
            "large",
            "very_large",
        ],
        default="unknown",
    )

    # -------------------------------------------------------------
    # Status
    # -------------------------------------------------------------

    if status_column in result.columns:
        result["gas_lng_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["gas_lng_status"] = "unknown"

    result["gas_lng_operational"] = (
        result["gas_lng_status"] == "operational"
    )

    # -------------------------------------------------------------
    # Proximity
    # -------------------------------------------------------------

    result["gas_lng_proximity_score"] = np.where(
        result["is_gas_lng_facility"]
        & result["gas_lng_distance_km"].notna(),
        np.exp(
            -result["gas_lng_distance_km"] / 10.0
        ),
        0.0,
    )

    # -------------------------------------------------------------
    # Context category
    # -------------------------------------------------------------

    result["gas_lng_context_category"] = np.select(
        [
            result["gas_lng_within_1km"],
            result["gas_lng_within_5km"],
            result["gas_lng_within_10km"],
            result["gas_lng_within_25km"],
            result["is_gas_lng_facility"],
        ],
        [
            "very_close",
            "close",
            "nearby",
            "regional",
            "distant",
        ],
        default="no_gas_lng_context",
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def gas_lng_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Generate a compact gas/LNG context summary.
    """

    if "event_id" in df.columns:
        event_count = int(
            df["event_id"].nunique()
        )
    else:
        event_count = int(len(df))

    is_facility = (
        df["is_gas_lng_facility"].astype(bool)
        if "is_gas_lng_facility" in df.columns
        else pd.Series(False, index=df.index)
    )

    is_lng = (
        df["is_lng_facility"].astype(bool)
        if "is_lng_facility" in df.columns
        else pd.Series(False, index=df.index)
    )

    within_10 = (
        df["gas_lng_within_10km"].astype(bool)
        if "gas_lng_within_10km" in df.columns
        else pd.Series(False, index=df.index)
    )

    capacity_available = (
        df["gas_lng_capacity_available"].astype(bool)
        if "gas_lng_capacity_available" in df.columns
        else pd.Series(False, index=df.index)
    )

    return {
        "event_count": event_count,
        "gas_lng_records": int(
            is_facility.sum()
        ),
        "lng_records": int(
            is_lng.sum()
        ),
        "events_with_gas_lng_within_10km": int(
            within_10.sum()
        ),
        "events_without_gas_lng_within_10km": int(
            (~within_10).sum()
        ),
        "capacity_available_records": int(
            capacity_available.sum()
        ),
    }


__all__ = [
    "identify_gas_lng_facilities",
    "build_gas_lng_capacity_features",
    "build_gas_lng_status_features",
    "build_gas_lng_event_features",
    "gas_lng_summary",
]