"""
THERMO-GUARD - Group 2: Wildfire Context
Post-Fire Verification

Purpose
-------
Evaluates evidence observed after a thermal event that may support
verification of continued fire-related activity or post-fire impact.

This module does NOT establish ground truth.
It produces a normalized verification evidence score for downstream
classification and analysis.

Main evidence
--------------
- subsequent thermal observations
- post-event activity
- burned-area evidence
- temporal proximity of follow-up observations
- persistence evidence

Main outputs
------------
- follow-up observation signal
- post-event activity signal
- burned-area verification signal
- temporal verification signal
- persistence verification signal
- post-fire verification score
- verification context classification
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

DEFAULT_MAX_FOLLOWUP_HOURS = 72.0
DEFAULT_ACTIVITY_SATURATION = 10.0

DEFAULT_WEIGHTS = {
    "followup_observations": 0.20,
    "post_event_activity": 0.20,
    "burned_area": 0.20,
    "temporal_proximity": 0.15,
    "persistence": 0.25,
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


def validate_fraction(
    value: float,
    name: str = "fraction",
) -> float:
    """Validate a normalized value in [0, 1]."""

    return _validate_numeric(
        value,
        name,
        minimum=0.0,
        maximum=1.0,
    )


def validate_count(
    value: float,
    name: str = "count",
) -> float:
    """Validate a non-negative count."""

    return _validate_numeric(
        value,
        name,
        minimum=0.0,
    )


def validate_weights(
    weights: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """Validate verification-score weights."""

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
# Follow-up observations
# ---------------------------------------------------------------------

def calculate_followup_observation_signal(
    followup_observation_count: float,
    saturation_count: float = DEFAULT_ACTIVITY_SATURATION,
) -> float:
    """
    Convert the number of subsequent observations into a normalized
    follow-up observation signal.
    """

    count = validate_count(
        followup_observation_count,
        "followup_observation_count",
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
# Post-event activity
# ---------------------------------------------------------------------

def calculate_post_event_activity_signal(
    post_event_activity_count: float,
    saturation_count: float = DEFAULT_ACTIVITY_SATURATION,
) -> float:
    """
    Convert subsequent thermal/activity observations into a
    normalized post-event activity signal.
    """

    count = validate_count(
        post_event_activity_count,
        "post_event_activity_count",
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
# Burned-area verification
# ---------------------------------------------------------------------

def calculate_burned_area_verification_signal(
    burned_area_evidence_score: float,
) -> float:
    """
    Validate burned-area evidence used for post-event verification.
    """

    return validate_fraction(
        burned_area_evidence_score,
        "burned_area_evidence_score",
    )


# ---------------------------------------------------------------------
# Temporal verification
# ---------------------------------------------------------------------

def calculate_temporal_verification_signal(
    followup_time_gap_hours: float,
    max_followup_hours: float = DEFAULT_MAX_FOLLOWUP_HOURS,
) -> float:
    """
    Convert the time gap between the event and follow-up evidence
    into a normalized temporal-verification signal.

    0 hours -> 1
    >= maximum follow-up window -> 0
    """

    gap = _validate_numeric(
        followup_time_gap_hours,
        "followup_time_gap_hours",
        minimum=0.0,
    )

    maximum = _validate_numeric(
        max_followup_hours,
        "max_followup_hours",
        minimum=0.0,
    )

    if maximum <= 0.0:
        raise ValueError(
            "max_followup_hours must be greater than zero"
        )

    signal = 1.0 - (gap / maximum)

    return float(np.clip(signal, 0.0, 1.0))


# ---------------------------------------------------------------------
# Persistence verification
# ---------------------------------------------------------------------

def calculate_persistence_verification_signal(
    persistence_score: float,
) -> float:
    """
    Validate persistence evidence generated by Group 1.
    """

    return validate_fraction(
        persistence_score,
        "persistence_score",
    )


# ---------------------------------------------------------------------
# Composite verification score
# ---------------------------------------------------------------------

def calculate_post_fire_verification_score(
    followup_observation_signal: float,
    post_event_activity_signal: float,
    burned_area_signal: float,
    temporal_proximity_signal: float,
    persistence_signal: float,
    weights: Optional[dict[str, float]] = None,
) -> float:
    """
    Fuse post-event evidence into a normalized verification score.
    """

    weights = validate_weights(weights)

    signals = {
        "followup_observations": followup_observation_signal,
        "post_event_activity": post_event_activity_signal,
        "burned_area": burned_area_signal,
        "temporal_proximity": temporal_proximity_signal,
        "persistence": persistence_signal,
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

def classify_post_fire_verification(
    verification_score: float,
) -> str:
    """
    Classify post-event verification evidence.

    < 0.35 -> low
    < 0.60 -> moderate
    < 0.80 -> high
    >= 0.80 -> strong
    """

    score = validate_fraction(
        verification_score,
        "verification_score",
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

def build_post_fire_verification_features(
    event_id,
    followup_observation_count: float,
    post_event_activity_count: float,
    burned_area_evidence_score: float,
    followup_time_gap_hours: float,
    persistence_score: float,
    saturation_count: float = DEFAULT_ACTIVITY_SATURATION,
    max_followup_hours: float = DEFAULT_MAX_FOLLOWUP_HOURS,
    weights: Optional[dict[str, float]] = None,
) -> dict:
    """
    Build post-fire verification features for one event.
    """

    followup_observation_count = validate_count(
        followup_observation_count,
        "followup_observation_count",
    )

    post_event_activity_count = validate_count(
        post_event_activity_count,
        "post_event_activity_count",
    )

    burned_area_evidence_score = validate_fraction(
        burned_area_evidence_score,
        "burned_area_evidence_score",
    )

    followup_time_gap_hours = _validate_numeric(
        followup_time_gap_hours,
        "followup_time_gap_hours",
        minimum=0.0,
    )

    persistence_score = validate_fraction(
        persistence_score,
        "persistence_score",
    )

    followup_signal = calculate_followup_observation_signal(
        followup_observation_count,
        saturation_count=saturation_count,
    )

    activity_signal = calculate_post_event_activity_signal(
        post_event_activity_count,
        saturation_count=saturation_count,
    )

    burned_signal = calculate_burned_area_verification_signal(
        burned_area_evidence_score
    )

    temporal_signal = calculate_temporal_verification_signal(
        followup_time_gap_hours,
        max_followup_hours=max_followup_hours,
    )

    persistence_signal = calculate_persistence_verification_signal(
        persistence_score
    )

    verification_score = calculate_post_fire_verification_score(
        followup_observation_signal=followup_signal,
        post_event_activity_signal=activity_signal,
        burned_area_signal=burned_signal,
        temporal_proximity_signal=temporal_signal,
        persistence_signal=persistence_signal,
        weights=weights,
    )

    context = classify_post_fire_verification(
        verification_score
    )

    return {
        "event_id": event_id,
        "followup_observation_count": followup_observation_count,
        "post_event_activity_count": post_event_activity_count,
        "burned_area_evidence_score": burned_area_evidence_score,
        "followup_time_gap_hours": followup_time_gap_hours,
        "persistence_score": persistence_score,
        "followup_observation_signal": followup_signal,
        "post_event_activity_signal": activity_signal,
        "burned_area_verification_signal": burned_signal,
        "temporal_verification_signal": temporal_signal,
        "persistence_verification_signal": persistence_signal,
        "post_fire_verification_score": verification_score,
        "post_fire_verification_context": context,
    }


def add_post_fire_verification(
    events: pd.DataFrame,
    followup_count_column: str = "followup_observation_count",
    activity_count_column: str = "post_event_activity_count",
    burned_area_column: str = "burned_area_evidence_score",
    time_gap_column: str = "followup_time_gap_hours",
    persistence_column: str = "persistence_score",
) -> pd.DataFrame:
    """
    Add post-fire verification features to an event DataFrame.

    Required columns
    ----------------
    event_id
    followup_observation_count
    post_event_activity_count
    burned_area_evidence_score
    followup_time_gap_hours
    persistence_score
    """

    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame")

    required_columns = [
        "event_id",
        followup_count_column,
        activity_count_column,
        burned_area_column,
        time_gap_column,
        persistence_column,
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

        feature = build_post_fire_verification_features(
            event_id=row["event_id"],
            followup_observation_count=row[
                followup_count_column
            ],
            post_event_activity_count=row[
                activity_count_column
            ],
            burned_area_evidence_score=row[
                burned_area_column
            ],
            followup_time_gap_hours=row[
                time_gap_column
            ],
            persistence_score=row[
                persistence_column
            ],
        )

        feature_rows.append(feature)

    feature_df = pd.DataFrame(feature_rows)

    result = result.merge(
        feature_df,
        on="event_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_post_fire"),
    )

    return result


# ---------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------

__all__ = [
    "calculate_followup_observation_signal",
    "calculate_post_event_activity_signal",
    "calculate_burned_area_verification_signal",
    "calculate_temporal_verification_signal",
    "calculate_persistence_verification_signal",
    "calculate_post_fire_verification_score",
    "classify_post_fire_verification",
    "build_post_fire_verification_features",
    "add_post_fire_verification",
]