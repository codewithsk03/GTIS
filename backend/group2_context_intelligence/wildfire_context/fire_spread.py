"""
THERMO-GUARD - Group 2: Wildfire Context
Fire Spread Intelligence

Purpose
-------
Derives observed fire-spread evidence from event-level observations.

This module does NOT predict future fire spread.
It measures whether an observed thermal event shows spatial/temporal
characteristics consistent with spreading fire activity.

Main outputs
------------
- spread distance
- spread duration
- spread rate
- directional consistency
- spatial expansion
- temporal spread signal
- spatial spread signal
- composite fire-spread evidence score
- fire-spread context classification
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

EARTH_RADIUS_KM = 6371.0088

DEFAULT_NEAR_DISTANCE_KM = 1.0
DEFAULT_FAR_DISTANCE_KM = 10.0

DEFAULT_MIN_SPREAD_RATE_KM_H = 0.05
DEFAULT_MAX_SPREAD_RATE_KM_H = 10.0

DEFAULT_WEIGHTS = {
    "spatial_expansion": 0.30,
    "spread_rate": 0.20,
    "directional_consistency": 0.15,
    "temporal_spread": 0.15,
    "spatial_spread": 0.20,
}


# ---------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------

def _validate_numeric(
    value: float,
    name: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    """Validate and return a numeric scalar."""

    if value is None:
        raise ValueError(f"{name} cannot be None")

    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")

    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")

    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")

    return value


def validate_coordinates(
    latitude: float,
    longitude: float,
) -> tuple[float, float]:
    """Validate geographic coordinates."""

    latitude = _validate_numeric(
        latitude,
        "latitude",
        minimum=-90.0,
        maximum=90.0,
    )

    longitude = _validate_numeric(
        longitude,
        "longitude",
        minimum=-180.0,
        maximum=180.0,
    )

    return latitude, longitude


def validate_time_order(
    start_time,
    end_time,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Validate event timestamps."""

    start = pd.Timestamp(start_time)
    end = pd.Timestamp(end_time)

    if pd.isna(start) or pd.isna(end):
        raise ValueError("start_time and end_time must be valid timestamps")

    if end < start:
        raise ValueError("end_time cannot be earlier than start_time")

    return start, end


def validate_weights(
    weights: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """Validate evidence-score weights."""

    if weights is None:
        weights = DEFAULT_WEIGHTS.copy()

    required = set(DEFAULT_WEIGHTS.keys())

    if set(weights.keys()) != required:
        raise ValueError(
            f"weights must contain exactly: {sorted(required)}"
        )

    validated = {}

    for key, value in weights.items():
        validated[key] = _validate_numeric(
            value,
            f"weight[{key}]",
            minimum=0.0,
            maximum=1.0,
        )

    total = sum(validated.values())

    if not np.isclose(total, 1.0, atol=1e-10):
        raise ValueError(
            f"weights must sum to 1.0; got {total}"
        )

    return validated


# ---------------------------------------------------------------------
# Geographic calculations
# ---------------------------------------------------------------------

def haversine_distance_km(
    latitude_1: float,
    longitude_1: float,
    latitude_2: float,
    longitude_2: float,
) -> float:
    """
    Calculate great-circle distance between two coordinates in km.
    """

    lat1, lon1 = validate_coordinates(latitude_1, longitude_1)
    lat2, lon2 = validate_coordinates(latitude_2, longitude_2)

    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)

    d_lat = np.radians(lat2 - lat1)
    d_lon = np.radians(lon2 - lon1)

    a = (
        np.sin(d_lat / 2.0) ** 2
        + np.cos(lat1_rad)
        * np.cos(lat2_rad)
        * np.sin(d_lon / 2.0) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    c = 2.0 * np.arcsin(np.sqrt(a))

    return float(EARTH_RADIUS_KM * c)


def calculate_spread_distance(
    start_latitude: float,
    start_longitude: float,
    end_latitude: float,
    end_longitude: float,
) -> float:
    """Calculate distance between event start and end locations."""

    return haversine_distance_km(
        start_latitude,
        start_longitude,
        end_latitude,
        end_longitude,
    )


# ---------------------------------------------------------------------
# Temporal calculations
# ---------------------------------------------------------------------

def calculate_spread_duration_hours(
    start_time,
    end_time,
) -> float:
    """Calculate event duration in hours."""

    start, end = validate_time_order(start_time, end_time)

    duration_seconds = (end - start).total_seconds()

    return float(max(duration_seconds, 0.0) / 3600.0)


def calculate_spread_rate_km_h(
    spread_distance_km: float,
    spread_duration_hours: float,
) -> float:
    """
    Calculate observed spatial spread rate.

    If duration is zero, returns zero when distance is zero.
    Otherwise raises an error because the rate is undefined.
    """

    distance = _validate_numeric(
        spread_distance_km,
        "spread_distance_km",
        minimum=0.0,
    )

    duration = _validate_numeric(
        spread_duration_hours,
        "spread_duration_hours",
        minimum=0.0,
    )

    if duration == 0.0:
        if distance == 0.0:
            return 0.0

        raise ValueError(
            "Non-zero spread distance cannot have zero duration"
        )

    return float(distance / duration)


# ---------------------------------------------------------------------
# Spread signals
# ---------------------------------------------------------------------

def calculate_spatial_expansion_signal(
    spread_distance_km: float,
    near_distance_km: float = DEFAULT_NEAR_DISTANCE_KM,
    far_distance_km: float = DEFAULT_FAR_DISTANCE_KM,
) -> float:
    """
    Convert spread distance into a normalized expansion signal.

    <= near_distance  -> 0
    >= far_distance   -> 1
    between them      -> linear interpolation
    """

    distance = _validate_numeric(
        spread_distance_km,
        "spread_distance_km",
        minimum=0.0,
    )

    near = _validate_numeric(
        near_distance_km,
        "near_distance_km",
        minimum=0.0,
    )

    far = _validate_numeric(
        far_distance_km,
        "far_distance_km",
        minimum=0.0,
    )

    if far <= near:
        raise ValueError(
            "far_distance_km must be greater than near_distance_km"
        )

    signal = (distance - near) / (far - near)

    return float(np.clip(signal, 0.0, 1.0))


def calculate_spread_rate_signal(
    spread_rate_km_h: float,
    min_rate_km_h: float = DEFAULT_MIN_SPREAD_RATE_KM_H,
    max_rate_km_h: float = DEFAULT_MAX_SPREAD_RATE_KM_H,
) -> float:
    """
    Normalize observed spread rate.

    Values below min_rate -> 0
    Values above max_rate  -> 1
    """

    rate = _validate_numeric(
        spread_rate_km_h,
        "spread_rate_km_h",
        minimum=0.0,
    )

    minimum = _validate_numeric(
        min_rate_km_h,
        "min_rate_km_h",
        minimum=0.0,
    )

    maximum = _validate_numeric(
        max_rate_km_h,
        "max_rate_km_h",
        minimum=0.0,
    )

    if maximum <= minimum:
        raise ValueError(
            "max_rate_km_h must be greater than min_rate_km_h"
        )

    signal = (rate - minimum) / (maximum - minimum)

    return float(np.clip(signal, 0.0, 1.0))


def calculate_temporal_spread_signal(
    spread_duration_hours: float,
    minimum_hours: float = 1.0,
    maximum_hours: float = 24.0,
) -> float:
    """
    Normalize the temporal extent of an observed spreading event.
    """

    duration = _validate_numeric(
        spread_duration_hours,
        "spread_duration_hours",
        minimum=0.0,
    )

    minimum = _validate_numeric(
        minimum_hours,
        "minimum_hours",
        minimum=0.0,
    )

    maximum = _validate_numeric(
        maximum_hours,
        "maximum_hours",
        minimum=0.0,
    )

    if maximum <= minimum:
        raise ValueError(
            "maximum_hours must be greater than minimum_hours"
        )

    signal = (duration - minimum) / (maximum - minimum)

    return float(np.clip(signal, 0.0, 1.0))


def calculate_spatial_spread_signal(
    spread_distance_km: float,
    maximum_distance_km: float = 10.0,
) -> float:
    """
    Normalize spatial spread distance.

    This is intentionally separate from the expansion signal so that
    the final evidence score can combine complementary indicators.
    """

    distance = _validate_numeric(
        spread_distance_km,
        "spread_distance_km",
        minimum=0.0,
    )

    maximum = _validate_numeric(
        maximum_distance_km,
        "maximum_distance_km",
        minimum=0.0,
    )

    if maximum <= 0.0:
        raise ValueError(
            "maximum_distance_km must be greater than zero"
        )

    return float(np.clip(distance / maximum, 0.0, 1.0))


# ---------------------------------------------------------------------
# Directional consistency
# ---------------------------------------------------------------------

def normalize_bearing_difference(
    bearing_difference_degrees: float,
) -> float:
    """
    Normalize an angular difference to [0, 180] degrees.
    """

    difference = _validate_numeric(
        bearing_difference_degrees,
        "bearing_difference_degrees",
        minimum=0.0,
    )

    difference = difference % 360.0

    if difference > 180.0:
        difference = 360.0 - difference

    return float(difference)


def calculate_directional_consistency(
    bearing_difference_degrees: float,
) -> float:
    """
    Convert directional disagreement into consistency.

    0° difference   -> 1
    180° difference -> 0
    """

    difference = normalize_bearing_difference(
        bearing_difference_degrees
    )

    consistency = 1.0 - (difference / 180.0)

    return float(np.clip(consistency, 0.0, 1.0))


# ---------------------------------------------------------------------
# Composite fire-spread evidence
# ---------------------------------------------------------------------

def calculate_fire_spread_evidence_score(
    spatial_expansion_signal: float,
    spread_rate_signal: float,
    directional_consistency: float,
    temporal_spread_signal: float,
    spatial_spread_signal: float,
    weights: Optional[dict[str, float]] = None,
) -> float:
    """
    Calculate normalized fire-spread evidence score.
    """

    weights = validate_weights(weights)

    signals = {
        "spatial_expansion": spatial_expansion_signal,
        "spread_rate": spread_rate_signal,
        "directional_consistency": directional_consistency,
        "temporal_spread": temporal_spread_signal,
        "spatial_spread": spatial_spread_signal,
    }

    validated_signals = {}

    for key, value in signals.items():
        validated_signals[key] = _validate_numeric(
            value,
            key,
            minimum=0.0,
            maximum=1.0,
        )

    score = sum(
        validated_signals[key] * weights[key]
        for key in validated_signals
    )

    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------
# Context classification
# ---------------------------------------------------------------------

def classify_fire_spread_context(
    evidence_score: float,
) -> str:
    """
    Classify observed fire-spread evidence.

    < 0.35 -> low
    < 0.60 -> moderate
    < 0.80 -> high
    >= 0.80 -> strong
    """

    score = _validate_numeric(
        evidence_score,
        "evidence_score",
        minimum=0.0,
        maximum=1.0,
    )

    if score < 0.35:
        return "low"

    if score < 0.60:
        return "moderate"

    if score < 0.80:
        return "high"

    return "strong"


# ---------------------------------------------------------------------
# Feature builder
# ---------------------------------------------------------------------

def build_fire_spread_features(
    event_id,
    start_latitude: float,
    start_longitude: float,
    end_latitude: float,
    end_longitude: float,
    start_time,
    end_time,
    bearing_difference_degrees: float = 0.0,
    near_distance_km: float = DEFAULT_NEAR_DISTANCE_KM,
    far_distance_km: float = DEFAULT_FAR_DISTANCE_KM,
    min_rate_km_h: float = DEFAULT_MIN_SPREAD_RATE_KM_H,
    max_rate_km_h: float = DEFAULT_MAX_SPREAD_RATE_KM_H,
    weights: Optional[dict[str, float]] = None,
) -> dict:
    """
    Build fire-spread features for one event.
    """

    start_latitude, start_longitude = validate_coordinates(
        start_latitude,
        start_longitude,
    )

    end_latitude, end_longitude = validate_coordinates(
        end_latitude,
        end_longitude,
    )

    start, end = validate_time_order(
        start_time,
        end_time,
    )

    spread_distance = calculate_spread_distance(
        start_latitude,
        start_longitude,
        end_latitude,
        end_longitude,
    )

    spread_duration_hours = calculate_spread_duration_hours(
        start,
        end,
    )

    spread_rate = calculate_spread_rate_km_h(
        spread_distance,
        spread_duration_hours,
    )

    spatial_expansion_signal = calculate_spatial_expansion_signal(
        spread_distance,
        near_distance_km=near_distance_km,
        far_distance_km=far_distance_km,
    )

    spread_rate_signal = calculate_spread_rate_signal(
        spread_rate,
        min_rate_km_h=min_rate_km_h,
        max_rate_km_h=max_rate_km_h,
    )

    directional_consistency = calculate_directional_consistency(
        bearing_difference_degrees
    )

    temporal_spread_signal = calculate_temporal_spread_signal(
        spread_duration_hours
    )

    spatial_spread_signal = calculate_spatial_spread_signal(
        spread_distance,
        maximum_distance_km=far_distance_km,
    )

    evidence_score = calculate_fire_spread_evidence_score(
        spatial_expansion_signal=spatial_expansion_signal,
        spread_rate_signal=spread_rate_signal,
        directional_consistency=directional_consistency,
        temporal_spread_signal=temporal_spread_signal,
        spatial_spread_signal=spatial_spread_signal,
        weights=weights,
    )

    context = classify_fire_spread_context(
        evidence_score
    )

    return {
        "event_id": event_id,
        "spread_distance_km": spread_distance,
        "spread_duration_hours": spread_duration_hours,
        "spread_rate_km_h": spread_rate,
        "spatial_expansion_signal": spatial_expansion_signal,
        "spread_rate_signal": spread_rate_signal,
        "directional_consistency": directional_consistency,
        "temporal_spread_signal": temporal_spread_signal,
        "spatial_spread_signal": spatial_spread_signal,
        "fire_spread_evidence_score": evidence_score,
        "fire_spread_context": context,
    }


def add_fire_spread_context(
    events: pd.DataFrame,
    start_latitude_column: str = "start_latitude",
    start_longitude_column: str = "start_longitude",
    end_latitude_column: str = "end_latitude",
    end_longitude_column: str = "end_longitude",
    start_time_column: str = "start_time",
    end_time_column: str = "end_time",
    bearing_difference_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    Add fire-spread features to an event DataFrame.

    Required columns
    ----------------
    event_id
    start_latitude
    start_longitude
    end_latitude
    end_longitude
    start_time
    end_time

    If a bearing-difference column is unavailable, directional
    consistency defaults to zero-degree difference (maximum consistency).
    """

    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame")

    required_columns = [
        "event_id",
        start_latitude_column,
        start_longitude_column,
        end_latitude_column,
        end_longitude_column,
        start_time_column,
        end_time_column,
    ]

    missing = [
        column
        for column in required_columns
        if column not in events.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    result = events.copy()

    features = []

    for _, row in result.iterrows():

        bearing_difference = 0.0

        if (
            bearing_difference_column is not None
            and bearing_difference_column in result.columns
        ):
            value = row[bearing_difference_column]

            if pd.notna(value):
                bearing_difference = float(value)

        feature_row = build_fire_spread_features(
            event_id=row["event_id"],
            start_latitude=row[start_latitude_column],
            start_longitude=row[start_longitude_column],
            end_latitude=row[end_latitude_column],
            end_longitude=row[end_longitude_column],
            start_time=row[start_time_column],
            end_time=row[end_time_column],
            bearing_difference_degrees=bearing_difference,
        )

        features.append(feature_row)

    feature_df = pd.DataFrame(features)

    feature_columns = [
        column
        for column in feature_df.columns
        if column != "event_id"
    ]

    result = result.merge(
        feature_df,
        on="event_id",
        how="left",
        validate="one_to_one",
    )

    return result


# ---------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------

__all__ = [
    "haversine_distance_km",
    "calculate_spread_distance",
    "calculate_spread_duration_hours",
    "calculate_spread_rate_km_h",
    "calculate_spatial_expansion_signal",
    "calculate_spread_rate_signal",
    "calculate_temporal_spread_signal",
    "calculate_spatial_spread_signal",
    "normalize_bearing_difference",
    "calculate_directional_consistency",
    "calculate_fire_spread_evidence_score",
    "classify_fire_spread_context",
    "build_fire_spread_features",
    "add_fire_spread_context",
]