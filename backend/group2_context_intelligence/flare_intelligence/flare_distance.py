"""
Thermo-Guard
Group 2 - Context Intelligence
Flare Intelligence

Distance and proximity features between thermal events
and known flare sources.

This module does NOT perform flare matching.
It operates on already matched event-flare records.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Distance calculation
# ---------------------------------------------------------------------

def haversine_distance_km(
    latitude_1,
    longitude_1,
    latitude_2,
    longitude_2,
) -> float:
    """Calculate great-circle distance between two points in km."""

    lat1 = np.radians(float(latitude_1))
    lon1 = np.radians(float(longitude_1))
    lat2 = np.radians(float(latitude_2))
    lon2 = np.radians(float(longitude_2))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    return float(
        6371.0088 * 2.0 * np.arcsin(np.sqrt(a))
    )


def add_flare_distance(
    events: pd.DataFrame,
    event_latitude_column: str = "latitude",
    event_longitude_column: str = "longitude",
    flare_latitude_column: str = "flare_latitude",
    flare_longitude_column: str = "flare_longitude",
) -> pd.DataFrame:
    """
    Add event-to-flare distance in kilometres.
    """

    required = [
        event_latitude_column,
        event_longitude_column,
        flare_latitude_column,
        flare_longitude_column,
    ]

    missing = [
        column
        for column in required
        if column not in events.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    result = events.copy()

    lat1 = pd.to_numeric(
        result[event_latitude_column],
        errors="coerce",
    )

    lon1 = pd.to_numeric(
        result[event_longitude_column],
        errors="coerce",
    )

    lat2 = pd.to_numeric(
        result[flare_latitude_column],
        errors="coerce",
    )

    lon2 = pd.to_numeric(
        result[flare_longitude_column],
        errors="coerce",
    )

    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad)
        * np.cos(lat2_rad)
        * np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    result["flare_distance_km"] = (
        6371.0088
        * 2.0
        * np.arcsin(np.sqrt(a))
    )

    invalid = (
        lat1.isna()
        | lon1.isna()
        | lat2.isna()
        | lon2.isna()
        | ~lat1.between(-90, 90)
        | ~lat2.between(-90, 90)
        | ~lon1.between(-180, 180)
        | ~lon2.between(-180, 180)
    )

    result.loc[
        invalid,
        "flare_distance_km",
    ] = np.nan

    return result


# ---------------------------------------------------------------------
# Proximity score
# ---------------------------------------------------------------------

def calculate_flare_proximity_score(
    events: pd.DataFrame,
    distance_column: str = "flare_distance_km",
    scale_km: float = 10.0,
) -> pd.DataFrame:
    """
    Calculate exponential flare proximity score.

    Score:
        1.0 -> zero distance
        approaches 0 -> increasing distance
    """

    if distance_column not in events.columns:
        raise ValueError(
            f"Missing column: {distance_column}"
        )

    if scale_km <= 0:
        raise ValueError(
            "scale_km must be greater than zero"
        )

    result = events.copy()

    distance = pd.to_numeric(
        result[distance_column],
        errors="coerce",
    )

    result["flare_proximity_score"] = np.where(
        distance.notna() & (distance >= 0),
        np.exp(-distance / scale_km),
        0.0,
    )

    return result


# ---------------------------------------------------------------------
# Distance bands
# ---------------------------------------------------------------------

def add_flare_distance_bands(
    events: pd.DataFrame,
    distance_column: str = "flare_distance_km",
) -> pd.DataFrame:
    """Add boolean distance bands around known flare sources."""

    if distance_column not in events.columns:
        raise ValueError(
            f"Missing column: {distance_column}"
        )

    result = events.copy()

    distance = pd.to_numeric(
        result[distance_column],
        errors="coerce",
    )

    result["flare_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["flare_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["flare_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    result["flare_within_25km"] = (
        distance <= 25.0
    ).fillna(False)

    result["flare_within_50km"] = (
        distance <= 50.0
    ).fillna(False)

    return result


# ---------------------------------------------------------------------
# Distance category
# ---------------------------------------------------------------------

def classify_flare_distance(
    events: pd.DataFrame,
    distance_column: str = "flare_distance_km",
) -> pd.DataFrame:
    """Classify event-to-flare proximity."""

    if distance_column not in events.columns:
        raise ValueError(
            f"Missing column: {distance_column}"
        )

    result = events.copy()

    distance = pd.to_numeric(
        result[distance_column],
        errors="coerce",
    )

    result["flare_distance_category"] = np.select(
        [
            distance.isna(),
            distance <= 1.0,
            distance <= 5.0,
            distance <= 10.0,
            distance <= 25.0,
            distance <= 50.0,
            distance > 50.0,
        ],
        [
            "unmatched",
            "very_close",
            "close",
            "nearby",
            "moderate",
            "distant",
            "far",
        ],
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Complete feature builder
# ---------------------------------------------------------------------

def build_flare_distance_features(
    events: pd.DataFrame,
    event_latitude_column: str = "latitude",
    event_longitude_column: str = "longitude",
    flare_latitude_column: str = "flare_latitude",
    flare_longitude_column: str = "flare_longitude",
    proximity_scale_km: float = 10.0,
) -> pd.DataFrame:
    """Build the complete flare-distance feature set."""

    result = add_flare_distance(
        events,
        event_latitude_column=event_latitude_column,
        event_longitude_column=event_longitude_column,
        flare_latitude_column=flare_latitude_column,
        flare_longitude_column=flare_longitude_column,
    )

    result = calculate_flare_proximity_score(
        result,
        distance_column="flare_distance_km",
        scale_km=proximity_scale_km,
    )

    result = add_flare_distance_bands(
        result,
        distance_column="flare_distance_km",
    )

    result = classify_flare_distance(
        result,
        distance_column="flare_distance_km",
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def flare_distance_summary(
    events: pd.DataFrame,
) -> dict:
    """Return summary statistics for flare proximity."""

    if "flare_distance_km" not in events.columns:
        raise ValueError(
            "flare_distance_km column is required"
        )

    distance = pd.to_numeric(
        events["flare_distance_km"],
        errors="coerce",
    )

    return {
        "event_count": int(len(events)),
        "matched_flare_records": int(distance.notna().sum()),
        "unmatched_flare_records": int(distance.isna().sum()),
        "within_1km": int((distance <= 1).sum()),
        "within_5km": int((distance <= 5).sum()),
        "within_10km": int((distance <= 10).sum()),
        "within_25km": int((distance <= 25).sum()),
        "within_50km": int((distance <= 50).sum()),
        "mean_distance_km": (
            float(distance.mean())
            if distance.notna().any()
            else np.nan
        ),
        "median_distance_km": (
            float(distance.median())
            if distance.notna().any()
            else np.nan
        ),
        "min_distance_km": (
            float(distance.min())
            if distance.notna().any()
            else np.nan
        ),
        "max_distance_km": (
            float(distance.max())
            if distance.notna().any()
            else np.nan
        ),
    }