"""
THERMO-GUARD - Group 2: Wildfire Context
Forest Fire Evidence

Purpose
-------
Derives contextual evidence indicating whether a thermal event is
associated with forest/vegetation fire conditions.

This module does NOT confirm that an event is a wildfire.
It produces normalized contextual evidence for downstream
classification.

Main outputs
------------
- forest proximity signal
- forest land-cover signal
- vegetation signal
- burned-area supporting signal
- seasonal forest-fire signal
- forest-fire evidence score
- forest-fire context classification
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

DEFAULT_NEAR_DISTANCE_KM = 1.0
DEFAULT_FAR_DISTANCE_KM = 10.0

DEFAULT_WEIGHTS = {
    "forest_proximity": 0.25,
    "forest_land_signal": 0.25,
    "vegetation_signal": 0.15,
    "burned_area_signal": 0.15,
    "seasonal_signal": 0.20,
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
    """Validate a normalized fraction."""

    return _validate_numeric(
        value,
        name,
        minimum=0.0,
        maximum=1.0,
    )


def validate_distance_km(
    value: float,
    name: str = "distance_km",
) -> float:
    """Validate distance in kilometres."""

    return _validate_numeric(
        value,
        name,
        minimum=0.0,
    )


def validate_month(
    month: int,
) -> int:
    """Validate calendar month."""

    try:
        month = int(month)
    except (TypeError, ValueError) as exc:
        raise ValueError("month must be an integer") from exc

    if month < 1 or month > 12:
        raise ValueError("month must be between 1 and 12")

    return month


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
# Forest proximity
# ---------------------------------------------------------------------

def calculate_forest_proximity_signal(
    distance_to_forest_km: float,
    near_distance_km: float = DEFAULT_NEAR_DISTANCE_KM,
    far_distance_km: float = DEFAULT_FAR_DISTANCE_KM,
) -> float:
    """
    Convert distance to forest into a normalized proximity signal.

    <= near distance -> 1
    >= far distance  -> 0
    between them     -> linear interpolation
    """

    distance = validate_distance_km(
        distance_to_forest_km,
        "distance_to_forest_km",
    )

    near = validate_distance_km(
        near_distance_km,
        "near_distance_km",
    )

    far = validate_distance_km(
        far_distance_km,
        "far_distance_km",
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
# Forest land-cover evidence
# ---------------------------------------------------------------------

def calculate_forest_land_signal(
    forest_fraction: float,
) -> float:
    """
    Convert forest land-cover fraction into a normalized signal.

    forest_fraction is expected to represent the proportion of the
    event's local area classified as forest/vegetation.
    """

    return validate_fraction(
        forest_fraction,
        "forest_fraction",
    )


def calculate_vegetation_signal(
    vegetation_fraction: float,
) -> float:
    """
    Convert vegetation fraction into a normalized vegetation signal.
    """

    return validate_fraction(
        vegetation_fraction,
        "vegetation_fraction",
    )


# ---------------------------------------------------------------------
# Seasonal forest-fire signal
# ---------------------------------------------------------------------

def calculate_seasonal_forest_fire_signal(
    month: int,
    high_risk_months: Optional[list[int]] = None,
    moderate_risk_months: Optional[list[int]] = None,
) -> float:
    """
    Estimate seasonal support for forest-fire context.

    Default:
        high-risk months     -> March, April, May, June
        moderate-risk months -> February, July, August, September

    This is a contextual prior, not a fire confirmation.
    """

    month = validate_month(month)

    if high_risk_months is None:
        high_risk_months = [3, 4, 5, 6]

    if moderate_risk_months is None:
        moderate_risk_months = [2, 7, 8, 9]

    high_risk_months = [
        validate_month(m)
        for m in high_risk_months
    ]

    moderate_risk_months = [
        validate_month(m)
        for m in moderate_risk_months
    ]

    if month in high_risk_months:
        return 1.0

    if month in moderate_risk_months:
        return 0.5

    return 0.0


# ---------------------------------------------------------------------
# Burned-area supporting evidence
# ---------------------------------------------------------------------

def calculate_burned_area_support_signal(
    burned_area_signal: float,
) -> float:
    """
    Validate and return burned-area supporting evidence.
    """

    return validate_fraction(
        burned_area_signal,
        "burned_area_signal",
    )


# ---------------------------------------------------------------------
# Composite forest-fire evidence
# ---------------------------------------------------------------------

def calculate_forest_fire_evidence_score(
    forest_proximity_signal: float,
    forest_land_signal: float,
    vegetation_signal: float,
    burned_area_signal: float,
    seasonal_signal: float,
    weights: Optional[dict[str, float]] = None,
) -> float:
    """
    Calculate normalized forest-fire contextual evidence score.
    """

    weights = validate_weights(weights)

    signals = {
        "forest_proximity": forest_proximity_signal,
        "forest_land_signal": forest_land_signal,
        "vegetation_signal": vegetation_signal,
        "burned_area_signal": burned_area_signal,
        "seasonal_signal": seasonal_signal,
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

def classify_forest_fire_context(
    evidence_score: float,
) -> str:
    """
    Classify forest-fire contextual evidence.

    < 0.35 -> low
    < 0.60 -> moderate
    < 0.80 -> high
    >= 0.80 -> strong
    """

    score = validate_fraction(
        evidence_score,
        "evidence_score",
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

def build_forest_fire_features(
    event_id,
    distance_to_forest_km: float,
    forest_fraction: float,
    vegetation_fraction: float,
    burned_area_signal: float,
    month: int,
    high_risk_months: Optional[list[int]] = None,
    moderate_risk_months: Optional[list[int]] = None,
    weights: Optional[dict[str, float]] = None,
) -> dict:
    """
    Build forest-fire evidence features for one event.
    """

    distance_to_forest_km = validate_distance_km(
        distance_to_forest_km,
        "distance_to_forest_km",
    )

    forest_fraction = validate_fraction(
        forest_fraction,
        "forest_fraction",
    )

    vegetation_fraction = validate_fraction(
        vegetation_fraction,
        "vegetation_fraction",
    )

    burned_area_signal = calculate_burned_area_support_signal(
        burned_area_signal
    )

    month = validate_month(month)

    forest_proximity_signal = calculate_forest_proximity_signal(
        distance_to_forest_km
    )

    forest_land_signal = calculate_forest_land_signal(
        forest_fraction
    )

    vegetation_signal = calculate_vegetation_signal(
        vegetation_fraction
    )

    seasonal_signal = calculate_seasonal_forest_fire_signal(
        month=month,
        high_risk_months=high_risk_months,
        moderate_risk_months=moderate_risk_months,
    )

    evidence_score = calculate_forest_fire_evidence_score(
        forest_proximity_signal=forest_proximity_signal,
        forest_land_signal=forest_land_signal,
        vegetation_signal=vegetation_signal,
        burned_area_signal=burned_area_signal,
        seasonal_signal=seasonal_signal,
        weights=weights,
    )

    context = classify_forest_fire_context(
        evidence_score
    )

    return {
        "event_id": event_id,
        "distance_to_forest_km": distance_to_forest_km,
        "forest_fraction": forest_fraction,
        "vegetation_fraction": vegetation_fraction,
        "burned_area_signal": burned_area_signal,
        "month": month,
        "forest_proximity_signal": forest_proximity_signal,
        "forest_land_signal": forest_land_signal,
        "vegetation_signal": vegetation_signal,
        "seasonal_forest_fire_signal": seasonal_signal,
        "forest_fire_evidence_score": evidence_score,
        "forest_fire_context": context,
    }


def add_forest_fire_context(
    events: pd.DataFrame,
    distance_column: str = "distance_to_forest_km",
    forest_fraction_column: str = "forest_fraction",
    vegetation_fraction_column: str = "vegetation_fraction",
    burned_area_signal_column: str = "burned_area_signal",
    month_column: str = "month",
) -> pd.DataFrame:
    """
    Add forest-fire evidence features to an event DataFrame.

    Required columns
    ----------------
    event_id
    distance_to_forest_km
    forest_fraction
    vegetation_fraction
    burned_area_signal
    month
    """

    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame")

    required_columns = [
        "event_id",
        distance_column,
        forest_fraction_column,
        vegetation_fraction_column,
        burned_area_signal_column,
        month_column,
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

        feature = build_forest_fire_features(
            event_id=row["event_id"],
            distance_to_forest_km=row[distance_column],
            forest_fraction=row[forest_fraction_column],
            vegetation_fraction=row[vegetation_fraction_column],
            burned_area_signal=row[burned_area_signal_column],
            month=row[month_column],
        )

        feature_rows.append(feature)

    feature_df = pd.DataFrame(feature_rows)

    result = result.merge(
        feature_df,
        on="event_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_forest_fire"),
    )

    return result


# ---------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------

__all__ = [
    "calculate_forest_proximity_signal",
    "calculate_forest_land_signal",
    "calculate_vegetation_signal",
    "calculate_seasonal_forest_fire_signal",
    "calculate_burned_area_support_signal",
    "calculate_forest_fire_evidence_score",
    "classify_forest_fire_context",
    "build_forest_fire_features",
    "add_forest_fire_context",
]