"""
Thermo-Guard
Group 2: Context Intelligence
Industrial Context: Refinery Intelligence

Purpose
-------
Derive refinery-specific contextual features for thermal events.

This module provides contextual evidence only.
It does not confirm that a thermal event is a refinery fire.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_REFINERY_TYPES = {
    "refinery",
    "oil_refinery",
    "petroleum_refinery",
    "petroleum",
    "crude_oil_refinery",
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


def _first_existing_column(
    df: pd.DataFrame,
    candidates: Iterable[str],
) -> Optional[str]:
    """Return the first available column."""
    for column in candidates:
        if column in df.columns:
            return column

    return None


# ---------------------------------------------------------------------
# Refinery identification
# ---------------------------------------------------------------------

def identify_refineries(
    facilities: pd.DataFrame,
    facility_type_column: str = "facility_type",
) -> pd.DataFrame:
    """
    Identify refinery facilities.
    """

    result = facilities.copy()

    if facility_type_column not in result.columns:
        raise ValueError(
            f"Required column '{facility_type_column}' not found."
        )

    normalized = result[facility_type_column].map(
        _normalize_text
    )

    result["is_refinery"] = normalized.isin(
        DEFAULT_REFINERY_TYPES
    )

    result["refinery_type"] = np.where(
        result["is_refinery"],
        normalized,
        "not_refinery",
    )

    result["refinery_context"] = np.where(
        result["is_refinery"],
        "petroleum_processing",
        "other_industrial",
    )

    return result


# ---------------------------------------------------------------------
# Refinery capacity
# ---------------------------------------------------------------------

def build_refinery_capacity_features(
    facilities: pd.DataFrame,
    capacity_column: str = "capacity_bpd",
) -> pd.DataFrame:
    """
    Normalize refinery throughput capacity.

    Capacity is expected in barrels per day (bpd).
    """

    result = facilities.copy()

    if capacity_column in result.columns:
        result["refinery_capacity_bpd"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["refinery_capacity_bpd"] = np.nan

    result["refinery_capacity_available"] = (
        result["refinery_capacity_bpd"].notna()
        & (result["refinery_capacity_bpd"] > 0)
    )

    result["refinery_capacity_band"] = "unknown"

    conditions = [
        result["refinery_capacity_bpd"].between(
            0,
            100_000,
            inclusive="right",
        ),
        result["refinery_capacity_bpd"].between(
            100_000,
            250_000,
            inclusive="right",
        ),
        result["refinery_capacity_bpd"].between(
            250_000,
            500_000,
            inclusive="right",
        ),
        result["refinery_capacity_bpd"] > 500_000,
    ]

    choices = [
        "small",
        "medium",
        "large",
        "very_large",
    ]

    result.loc[
        result["refinery_capacity_bpd"].notna(),
        "refinery_capacity_band",
    ] = np.select(
        conditions,
        choices,
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Refinery status
# ---------------------------------------------------------------------

def build_refinery_status_features(
    facilities: pd.DataFrame,
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build refinery operational-status indicators.
    """

    result = facilities.copy()

    if status_column in result.columns:
        result["refinery_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["refinery_status"] = "unknown"

    result["refinery_operational"] = (
        result["refinery_status"] == "operational"
    )

    result["refinery_non_operational"] = (
        result["refinery_status"].isin(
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
# Event-level refinery context
# ---------------------------------------------------------------------

def build_refinery_event_features(
    events: pd.DataFrame,
    facility_type_column: str = "facility_type",
    distance_column: str = "facility_distance_km",
    capacity_column: str = "capacity_bpd",
    status_column: str = "facility_status",
) -> pd.DataFrame:
    """
    Build refinery contextual features for thermal events.

    Expected columns where available:

    - event_id
    - facility_type
    - facility_distance_km
    - capacity_bpd
    - facility_status
    """

    result = events.copy()

    if "event_id" not in result.columns:
        raise ValueError(
            "Required column 'event_id' not found."
        )

    # -------------------------------------------------------------
    # Refinery identification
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

    result["is_refinery"] = normalized_type.isin(
        DEFAULT_REFINERY_TYPES
    )

    # -------------------------------------------------------------
    # Distance
    # -------------------------------------------------------------

    if distance_column in result.columns:
        result["refinery_distance_km"] = pd.to_numeric(
            result[distance_column],
            errors="coerce",
        )
    else:
        result["refinery_distance_km"] = np.nan

    result["refinery_within_1km"] = (
        result["is_refinery"]
        & result["refinery_distance_km"].le(1)
    )

    result["refinery_within_5km"] = (
        result["is_refinery"]
        & result["refinery_distance_km"].le(5)
    )

    result["refinery_within_10km"] = (
        result["is_refinery"]
        & result["refinery_distance_km"].le(10)
    )

    result["refinery_within_25km"] = (
        result["is_refinery"]
        & result["refinery_distance_km"].le(25)
    )

    # -------------------------------------------------------------
    # Capacity
    # -------------------------------------------------------------

    if capacity_column in result.columns:
        result["refinery_capacity_bpd"] = pd.to_numeric(
            result[capacity_column],
            errors="coerce",
        )
    else:
        result["refinery_capacity_bpd"] = np.nan

    result["refinery_capacity_available"] = (
        result["refinery_capacity_bpd"].notna()
        & (result["refinery_capacity_bpd"] > 0)
    )

    # -------------------------------------------------------------
    # Status
    # -------------------------------------------------------------

    if status_column in result.columns:
        result["refinery_status"] = (
            result[status_column]
            .map(_normalize_text)
            .replace("", "unknown")
        )
    else:
        result["refinery_status"] = "unknown"

    result["refinery_operational"] = (
        result["refinery_status"] == "operational"
    )

    # -------------------------------------------------------------
    # Proximity
    # -------------------------------------------------------------

    result["refinery_proximity_score"] = np.where(
        result["is_refinery"]
        & result["refinery_distance_km"].notna(),
        np.exp(
            -result["refinery_distance_km"] / 10.0
        ),
        0.0,
    )

    # -------------------------------------------------------------
    # Context category
    # -------------------------------------------------------------

    result["refinery_context_category"] = np.select(
        [
            result["refinery_within_1km"],
            result["refinery_within_5km"],
            result["refinery_within_10km"],
            result["refinery_within_25km"],
            result["is_refinery"],
        ],
        [
            "very_close",
            "close",
            "nearby",
            "regional",
            "distant",
        ],
        default="no_refinery_context",
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def refinery_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Generate a compact refinery-context summary.
    """

    if "event_id" in df.columns:
        event_count = int(
            df["event_id"].nunique()
        )
    else:
        event_count = int(len(df))

    is_refinery = (
        df["is_refinery"].astype(bool)
        if "is_refinery" in df.columns
        else pd.Series(False, index=df.index)
    )

    within_10 = (
        df["refinery_within_10km"].astype(bool)
        if "refinery_within_10km" in df.columns
        else pd.Series(False, index=df.index)
    )

    capacity_available = (
        df["refinery_capacity_available"].astype(bool)
        if "refinery_capacity_available" in df.columns
        else pd.Series(False, index=df.index)
    )

    return {
        "event_count": event_count,
        "refinery_records": int(
            is_refinery.sum()
        ),
        "events_with_refinery_within_10km": int(
            within_10.sum()
        ),
        "events_without_refinery_within_10km": int(
            (~within_10).sum()
        ),
        "capacity_available_records": int(
            capacity_available.sum()
        ),
    }


__all__ = [
    "identify_refineries",
    "build_refinery_capacity_features",
    "build_refinery_status_features",
    "build_refinery_event_features",
    "refinery_summary",
]