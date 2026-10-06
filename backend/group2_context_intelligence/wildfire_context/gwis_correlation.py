"""
THERMO-GUARD - Group 2: Wildfire Context
GWIS Correlation Intelligence

Purpose
-------
Derives contextual correlation between a thermal event and nearby/
temporally related wildfire activity reported by GWIS.

This module does NOT confirm that a FIRMS thermal anomaly is a wildfire.
It produces normalized contextual evidence for downstream classification.

Main outputs
------------
- wildfire proximity signal
- temporal overlap signal
- wildfire activity signal
- wildfire confidence signal
- correlation score
- wildfire correlation context
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

DEFAULT_NEAR_DISTANCE_KM = 1.0
DEFAULT_FAR_DISTANCE_KM = 25.0

DEFAULT_MAX_TIME_GAP_HOURS = 24.0

DEFAULT_WEIGHTS = {
    "proximity": 0.30,
    "temporal_overlap": 0.25,
    "wildfire_activity": 0.20,
    "wildfire_confidence": 0.25,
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
    """Validate a numeric scalar."""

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


def validate_distance_km(
    distance_km: float,
) -> float:
    """Validate distance in kilometres."""

    return _validate_numeric(
        distance_km,
        "distance_km",
        minimum=0.0,
    )


def validate_fraction(
    value: float,
    name: str = "fraction",
) -> float:
    """Validate a normalized fraction."""

    return _validate_numeric(
        value,
        name,
        minimum=0.0,
        maximum=1.0,
    )


def validate_time_gap_hours(
    time_gap_hours: float,
) -> float:
    """Validate temporal gap in hours."""

    return _validate_numeric(
        time_gap_hours,
        "time_gap_hours",
        minimum=0.0,
    )


def validate_weights(
    weights: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """Validate correlation-score weights."""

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
# Geographic correlation
# ---------------------------------------------------------------------

def calculate_wildfire_proximity_signal(
    distance_to_wildfire_km: float,
    near_distance_km: float = DEFAULT_NEAR_DISTANCE_KM,
    far_distance_km: float = DEFAULT_FAR_DISTANCE_KM,
) -> float:
    """
    Convert distance to wildfire activity into a normalized signal.

    <= near distance -> 1
    >= far distance  -> 0
    between them     -> linear interpolation
    """

    distance = validate_distance_km(
        distance_to_wildfire_km
    )

    near = validate_distance_km(
        near_distance_km
    )

    far = validate_distance_km(
        far_distance_km
    )

    if far <= near:
        raise ValueError(
            "far_distance_km must be greater than near_distance_km"
        )

    if distance <= near:
        return 1.0

    if distance >= far:
        return 0.0

    signal = (far - distance) / (far - near)

    return float(np.clip(signal, 0.0, 1.0))


# ---------------------------------------------------------------------
# Temporal correlation
# ---------------------------------------------------------------------

def calculate_temporal_overlap_signal(
    time_gap_hours: float,
    max_time_gap_hours: float = DEFAULT_MAX_TIME_GAP_HOURS,
) -> float:
    """
    Convert temporal separation from wildfire activity into
    a normalized temporal-overlap/correlation signal.

    0 hours       -> 1
    >= max gap    -> 0
    """

    gap = validate_time_gap_hours(
        time_gap_hours
    )

    maximum = _validate_numeric(
        max_time_gap_hours,
        "max_time_gap_hours",
        minimum=0.0,
    )

    if maximum <= 0.0:
        raise ValueError(
            "max_time_gap_hours must be greater than zero"
        )

    signal = 1.0 - (gap / maximum)

    return float(np.clip(signal, 0.0, 1.0))


# ---------------------------------------------------------------------
# Wildfire activity
# ---------------------------------------------------------------------

def calculate_wildfire_activity_signal(
    wildfire_activity_count: float,
    saturation_count: float = 10.0,
) -> float:
    """
    Convert nearby wildfire activity count into a normalized signal.

    Count = 0       -> 0
    Count >= saturation -> 1
    """

    count = _validate_numeric(
        wildfire_activity_count,
        "wildfire_activity_count",
        minimum=0.0,
    )

    saturation = _validate_numeric(
        saturation_count,
        "saturation_count",
        minimum=0.0,
    )

    if saturation <= 0.0:
        raise ValueError(
            "saturation_count must be greater than zero"
        )

    signal = count / saturation

    return float(np.clip(signal, 0.0, 1.0))


# ---------------------------------------------------------------------
# Wildfire confidence
# ---------------------------------------------------------------------

def calculate_wildfire_confidence_signal(
    wildfire_confidence: float,
    confidence_scale: float = 100.0,
) -> float:
    """
    Normalize wildfire confidence to [0, 1].

    Example:
        80 on a 0-100 scale -> 0.80
    """

    confidence = _validate_numeric(
        wildfire_confidence,
        "wildfire_confidence",
        minimum=0.0,
    )

    scale = _validate_numeric(
        confidence_scale,
        "confidence_scale",
        minimum=0.0,
    )

    if scale <= 0.0:
        raise ValueError(
            "confidence_scale must be greater than zero"
        )

    signal = confidence / scale

    return float(np.clip(signal, 0.0, 1.0))


# ---------------------------------------------------------------------
# Composite correlation
# ---------------------------------------------------------------------

def calculate_gwis_correlation_score(
    proximity_signal: float,
    temporal_overlap_signal: float,
    wildfire_activity_signal: float,
    wildfire_confidence_signal: float,
    weights: Optional[dict[str, float]] = None,
) -> float:
    """
    Calculate normalized GWIS wildfire-correlation evidence score.
    """

    weights = validate_weights(weights)

    signals = {
        "proximity": proximity_signal,
        "temporal_overlap": temporal_overlap_signal,
        "wildfire_activity": wildfire_activity_signal,
        "wildfire_confidence": wildfire_confidence_signal,
    }

    validated = {}

    for key, value in signals.items():
        validated[key] = validate_fraction(
            value,
            key,
        )

    score = sum(
        validated[key] * weights[key]
        for key in validated
    )

    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------
# Context classification
# ---------------------------------------------------------------------

def classify_gwis_correlation_context(
    correlation_score: float,
) -> str:
    """
    Classify wildfire correlation evidence.

    < 0.35 -> low
    < 0.60 -> moderate
    < 0.80 -> high
    >= 0.80 -> strong
    """

    score = validate_fraction(
        correlation_score,
        "correlation_score",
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

def build_gwis_correlation_features(
    event_id,
    distance_to_wildfire_km: float,
    time_gap_hours: float,
    wildfire_activity_count: float,
    wildfire_confidence: float,
    near_distance_km: float = DEFAULT_NEAR_DISTANCE_KM,
    far_distance_km: float = DEFAULT_FAR_DISTANCE_KM,
    max_time_gap_hours: float = DEFAULT_MAX_TIME_GAP_HOURS,
    saturation_count: float = 10.0,
    confidence_scale: float = 100.0,
    weights: Optional[dict[str, float]] = None,
) -> dict:
    """
    Build GWIS correlation features for one thermal event.
    """

    distance_to_wildfire_km = validate_distance_km(
        distance_to_wildfire_km
    )

    time_gap_hours = validate_time_gap_hours(
        time_gap_hours
    )

    wildfire_activity_count = _validate_numeric(
        wildfire_activity_count,
        "wildfire_activity_count",
        minimum=0.0,
    )

    wildfire_confidence = _validate_numeric(
        wildfire_confidence,
        "wildfire_confidence",
        minimum=0.0,
    )

    proximity_signal = calculate_wildfire_proximity_signal(
        distance_to_wildfire_km,
        near_distance_km=near_distance_km,
        far_distance_km=far_distance_km,
    )

    temporal_overlap_signal = calculate_temporal_overlap_signal(
        time_gap_hours,
        max_time_gap_hours=max_time_gap_hours,
    )

    activity_signal = calculate_wildfire_activity_signal(
        wildfire_activity_count,
        saturation_count=saturation_count,
    )

    confidence_signal = calculate_wildfire_confidence_signal(
        wildfire_confidence,
        confidence_scale=confidence_scale,
    )

    correlation_score = calculate_gwis_correlation_score(
        proximity_signal=proximity_signal,
        temporal_overlap_signal=temporal_overlap_signal,
        wildfire_activity_signal=activity_signal,
        wildfire_confidence_signal=confidence_signal,
        weights=weights,
    )

    context = classify_gwis_correlation_context(
        correlation_score
    )

    return {
        "event_id": event_id,
        "distance_to_wildfire_km": distance_to_wildfire_km,
        "time_gap_hours": time_gap_hours,
        "wildfire_activity_count": wildfire_activity_count,
        "wildfire_confidence": wildfire_confidence,
        "wildfire_proximity_signal": proximity_signal,
        "temporal_overlap_signal": temporal_overlap_signal,
        "wildfire_activity_signal": activity_signal,
        "wildfire_confidence_signal": confidence_signal,
        "gwis_correlation_score": correlation_score,
        "gwis_correlation_context": context,
    }


def add_gwis_correlation_context(
    events: pd.DataFrame,
    distance_column: str = "distance_to_wildfire_km",
    time_gap_column: str = "time_gap_hours",
    activity_count_column: str = "wildfire_activity_count",
    confidence_column: str = "wildfire_confidence",
) -> pd.DataFrame:
    """
    Add GWIS wildfire-correlation features to an event DataFrame.

    Required columns
    ----------------
    event_id
    distance_to_wildfire_km
    time_gap_hours
    wildfire_activity_count
    wildfire_confidence
    """

    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame")

    required_columns = [
        "event_id",
        distance_column,
        time_gap_column,
        activity_count_column,
        confidence_column,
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

    feature_rows = []

    for _, row in result.iterrows():

        feature = build_gwis_correlation_features(
            event_id=row["event_id"],
            distance_to_wildfire_km=row[distance_column],
            time_gap_hours=row[time_gap_column],
            wildfire_activity_count=row[activity_count_column],
            wildfire_confidence=row[confidence_column],
        )

        feature_rows.append(feature)

    feature_df = pd.DataFrame(feature_rows)

    result = result.merge(
        feature_df,
        on="event_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_gwis"),
    )

    return result


# ---------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------

__all__ = [
    "calculate_wildfire_proximity_signal",
    "calculate_temporal_overlap_signal",
    "calculate_wildfire_activity_signal",
    "calculate_wildfire_confidence_signal",
    "calculate_gwis_correlation_score",
    "classify_gwis_correlation_context",
    "build_gwis_correlation_features",
    "add_gwis_correlation_context",
]