"""
Thermo-Guard
Group 2: Context Intelligence
Industrial Context: Mining Intelligence

Purpose
-------
Derive mining-specific contextual features for thermal events.

This module provides contextual evidence only.
It does not confirm that a thermal event is a mining fire.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_MINING_TYPES = {
    "mine",
    "coal_mine",
    "open_pit_mine",
    "underground_mine",
    "iron_ore_mine",
    "mining_site",
    "mining_area",
    "quarry",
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
# Mining identification
# ---------------------------------------------------------------------

def identify_mining_sites(
    facilities: pd.DataFrame,
    facility_type_column: str = "facility_type",
) -> pd.DataFrame:
    """
    Identify mining facilities from a facility dataset.
    """

    result = facilities.copy()

    if facility_type_column not in result.columns:
        raise ValueError(
            f"Required column '{facility_type_column}' not found."
        )

    normalized = result[facility_type_column].map(
        _normalize_text
    )

    result["is_mining_site"] = normalized.isin(
        DEFAULT_MINING_TYPES
    )

    result["mining_type"] = np.where(
        result["is_mining_site"],
        normalized,
        "not_mining",
    )

    result["mining_context"] = np.where(
        result["is_mining_site"],
        "mineral_extraction",
        "other_industrial",
    )

    return result


# ---------------------------------------------------------------------
# Mining capacity
# ---------------------------------------------------------------------

def build_mining_capacity_features(
    facilities: pd.DataFrame,
    capacity_column: str = "capacity_tonnes_year",
) -> pd.DataFrame:
    """
    Normalize mining production capacity.

    Capacity is expected in tonnes per year.
    """

    result = facilities.copy()

    if capacity_column in result.columns:
        result["mining_capacity_tonnes_year"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["mining_capacity_tonnes_year"] = np.nan

    result["mining_capacity_available"] = (
        result["mining_capacity_tonnes_year"].notna()
        & (result["mining_capacity_tonnes_year"] > 0)
    )

    result["mining_capacity_band"] = "unknown"

    conditions = [
        result["mining_capacity_tonnes_year"].between(
            0,
            1_000_000,
            inclusive="right",
        ),
        result["mining_capacity_tonnes_year"].between(
            1_000_000,
            5_000_000,
            inclusive="right",
        ),
        result["mining_capacity_tonnes_year"].between(
            5_000_000,
            10_000_000,
            inclusive="right",
        ),
        result["mining_capacity_tonnes_year"] > 10_000_000,
    ]

    choices = [
        "small",
        "medium",
        "large",
        "very_large",
    ]

    result.loc[
        result["mining_capacity_tonnes_year"].notna(),
        "mining_capacity_band",
    ] = np.select(
        conditions,
        choices,
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Mining status
# ---------------------------------------------------------------------

def build_mining_status_features(
    facilities: pd.DataFrame,
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build mining operational-status indicators.
    """

    result = facilities.copy()

    if status_column in result.columns:
        result["mining_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["mining_status"] = "unknown"

    result["mining_operational"] = (
        result["mining_status"] == "operational"
    )

    result["mining_non_operational"] = (
        result["mining_status"].isin(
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
# Mining type classification
# ---------------------------------------------------------------------

def classify_mining_type(
    df: pd.DataFrame,
    mining_type_column: str = "mining_type",
) -> pd.DataFrame:
    """
    Derive broad mining categories.
    """

    result = df.copy()

    if mining_type_column not in result.columns:
        result["mining_type_group"] = "unknown"
        return result

    normalized = result[mining_type_column].map(
        _normalize_text
    )

    result["mining_type_group"] = np.select(
        [
            normalized.str.contains(
                "coal",
                na=False,
            ),
            normalized.str.contains(
                "iron",
                na=False,
            )
            | normalized.str.contains(
                "ore",
                na=False,
            ),
            normalized.str.contains(
                "quarry",
                na=False,
            ),
            normalized.isin(
                DEFAULT_MINING_TYPES
            ),
        ],
        [
            "coal_mining",
            "metal_ore_mining",
            "quarry",
            "general_mining",
        ],
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Event-level mining context
# ---------------------------------------------------------------------

def build_mining_event_features(
    events: pd.DataFrame,
    facility_type_column: str = "facility_type",
    distance_column: str = "facility_distance_km",
    capacity_column: str = "capacity_tonnes_year",
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build mining contextual features for thermal events.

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
    # Mining identification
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

    result["is_mining_site"] = normalized_type.isin(
        DEFAULT_MINING_TYPES
    )

    result["mining_type"] = np.where(
        result["is_mining_site"],
        normalized_type,
        "not_mining",
    )

    # -------------------------------------------------------------
    # Mining category
    # -------------------------------------------------------------

    result["mining_type_group"] = np.select(
        [
            result["mining_type"].str.contains(
                "coal",
                na=False,
            ),
            result["mining_type"].str.contains(
                "iron",
                na=False,
            )
            | result["mining_type"].str.contains(
                "ore",
                na=False,
            ),
            result["mining_type"].str.contains(
                "quarry",
                na=False,
            ),
            result["is_mining_site"],
        ],
        [
            "coal_mining",
            "metal_ore_mining",
            "quarry",
            "general_mining",
        ],
        default="unknown",
    )

    # -------------------------------------------------------------
    # Distance
    # -------------------------------------------------------------

    if distance_column in result.columns:
        result["mining_distance_km"] = pd.to_numeric(
            result[distance_column],
            errors="coerce",
        )
    else:
        result["mining_distance_km"] = np.nan

    result["mining_within_1km"] = (
        result["is_mining_site"]
        & result["mining_distance_km"].le(1)
    )

    result["mining_within_5km"] = (
        result["is_mining_site"]
        & result["mining_distance_km"].le(5)
    )

    result["mining_within_10km"] = (
        result["is_mining_site"]
        & result["mining_distance_km"].le(10)
    )

    result["mining_within_25km"] = (
        result["is_mining_site"]
        & result["mining_distance_km"].le(25)
    )

    # -------------------------------------------------------------
    # Capacity
    # -------------------------------------------------------------

    if capacity_column in result.columns:
        result["mining_capacity_tonnes_year"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["mining_capacity_tonnes_year"] = np.nan

    result["mining_capacity_available"] = (
        result["mining_capacity_tonnes_year"].notna()
        & (result["mining_capacity_tonnes_year"] > 0)
    )

    # -------------------------------------------------------------
    # Capacity band
    # -------------------------------------------------------------

    result["mining_capacity_band"] = np.select(
        [
            result["mining_capacity_tonnes_year"].between(
                0,
                1_000_000,
                inclusive="right",
            ),
            result["mining_capacity_tonnes_year"].between(
                1_000_000,
                5_000_000,
                inclusive="right",
            ),
            result["mining_capacity_tonnes_year"].between(
                5_000_000,
                10_000_000,
                inclusive="right",
            ),
            result["mining_capacity_tonnes_year"] > 10_000_000,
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
        result["mining_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["mining_status"] = "unknown"

    result["mining_operational"] = (
        result["mining_status"] == "operational"
    )

    # -------------------------------------------------------------
    # Proximity score
    # -------------------------------------------------------------

    result["mining_proximity_score"] = np.where(
        result["is_mining_site"]
        & result["mining_distance_km"].notna(),
        np.exp(
            -result["mining_distance_km"] / 10.0
        ),
        0.0,
    )

    # -------------------------------------------------------------
    # Context category
    # -------------------------------------------------------------

    result["mining_context_category"] = np.select(
        [
            result["mining_within_1km"],
            result["mining_within_5km"],
            result["mining_within_10km"],
            result["mining_within_25km"],
            result["is_mining_site"],
        ],
        [
            "very_close",
            "close",
            "nearby",
            "regional",
            "distant",
        ],
        default="no_mining_context",
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def mining_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Generate a compact mining-context summary.
    """

    if "event_id" in df.columns:
        event_count = int(
            df["event_id"].nunique()
        )
    else:
        event_count = int(len(df))

    is_mining = (
        df["is_mining_site"].astype(bool)
        if "is_mining_site" in df.columns
        else pd.Series(False, index=df.index)
    )

    within_10 = (
        df["mining_within_10km"].astype(bool)
        if "mining_within_10km" in df.columns
        else pd.Series(False, index=df.index)
    )

    capacity_available = (
        df["mining_capacity_available"].astype(bool)
        if "mining_capacity_available" in df.columns
        else pd.Series(False, index=df.index)
    )

    return {
        "event_count": event_count,
        "mining_records": int(
            is_mining.sum()
        ),
        "events_with_mining_within_10km": int(
            within_10.sum()
        ),
        "events_without_mining_within_10km": int(
            (~within_10).sum()
        ),
        "capacity_available_records": int(
            capacity_available.sum()
        ),
    }


__all__ = [
    "identify_mining_sites",
    "build_mining_capacity_features",
    "build_mining_status_features",
    "classify_mining_type",
    "build_mining_event_features",
    "mining_summary",
]