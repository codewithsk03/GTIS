"""
Agricultural burning context utilities for Group 2.

Provides deterministic contextual features for identifying whether
a thermal event is consistent with agricultural burning.

Features:
- agricultural-land proximity
- agricultural land-cover signal
- seasonal burning signal
- agricultural burning likelihood
- event-level agricultural burning context

This module provides contextual evidence only. It does not
confirm that an event is an agricultural fire.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ============================================================
# VALIDATION
# ============================================================

def validate_fraction(
    value: float,
    name: str = "fraction",
) -> float:
    """Validate a normalized value between 0 and 1."""

    value = float(value)

    if not np.isfinite(value):
        raise ValueError(
            f"{name} must be finite."
        )

    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"{name} must be between 0 and 1."
        )

    return value


def validate_distance_km(
    distance_km: float,
    name: str = "distance_km",
) -> float:
    """Validate a non-negative geographic distance."""

    value = float(distance_km)

    if not np.isfinite(value):
        raise ValueError(
            f"{name} must be finite."
        )

    if value < 0:
        raise ValueError(
            f"{name} cannot be negative."
        )

    return value


# ============================================================
# AGRICULTURAL PROXIMITY
# ============================================================

def calculate_agricultural_proximity_signal(
    distance_to_agricultural_land_km: float,
    near_distance_km: float = 1.0,
    far_distance_km: float = 10.0,
) -> float:
    """
    Calculate proximity signal to agricultural land.

    Returns:
        1 = very close to agricultural land
        0 = far from agricultural land
    """

    distance = validate_distance_km(
        distance_to_agricultural_land_km,
        "distance_to_agricultural_land_km",
    )

    if near_distance_km < 0:
        raise ValueError(
            "near_distance_km cannot be negative."
        )

    if far_distance_km <= near_distance_km:
        raise ValueError(
            "far_distance_km must be greater "
            "than near_distance_km."
        )

    signal = (
        far_distance_km - distance
    ) / (
        far_distance_km - near_distance_km
    )

    if distance <= near_distance_km:
        return 1.0

    if distance >= far_distance_km:
        return 0.0

    return float(
        np.clip(
            signal,
            0.0,
            1.0,
        )
    )


# ============================================================
# AGRICULTURAL LAND-COVER SIGNAL
# ============================================================

def calculate_agricultural_land_signal(
    agricultural_fraction: float,
) -> float:
    """
    Convert agricultural land fraction into a normalized signal.

    Example:
        0.0 = no agricultural land
        1.0 = entirely agricultural
    """

    return validate_fraction(
        agricultural_fraction,
        "agricultural_fraction",
    )


# ============================================================
# SEASONAL BURNING SIGNAL
# ============================================================

def calculate_seasonal_burning_signal(
    month: int,
    burning_months: tuple[int, ...] = (
        10,
        11,
        12,
        4,
        5,
    ),
) -> float:
    """
    Calculate a simple agricultural-burning seasonal signal.

    The default months represent common crop-residue-burning
    periods used as contextual evidence.

    This is a heuristic signal and should be calibrated using
    regional historical observations before operational use.
    """

    month = int(month)

    if not 1 <= month <= 12:
        raise ValueError(
            "month must be between 1 and 12."
        )

    normalized_months = {
        int(value)
        for value in burning_months
    }

    return float(
        1.0
        if month in normalized_months
        else 0.0
    )


# ============================================================
# TEMPORAL BURNING SIGNAL
# ============================================================

def calculate_burning_frequency_signal(
    agricultural_burning_events: float,
    observation_window_days: float = 30.0,
    reference_events_per_window: float = 10.0,
) -> float:
    """
    Normalize agricultural-burning event frequency.

    Higher frequency means stronger agricultural-burning context.
    """

    events = float(
        agricultural_burning_events
    )

    if not np.isfinite(events):
        raise ValueError(
            "agricultural_burning_events must be finite."
        )

    if events < 0:
        raise ValueError(
            "agricultural_burning_events cannot be negative."
        )

    window = float(
        observation_window_days
    )

    reference = float(
        reference_events_per_window
    )

    if window <= 0:
        raise ValueError(
            "observation_window_days must be greater than 0."
        )

    if reference <= 0:
        raise ValueError(
            "reference_events_per_window must be greater than 0."
        )

    signal = (
        events / reference
    )

    return float(
        np.clip(
            signal,
            0.0,
            1.0,
        )
    )


# ============================================================
# COMPOSITE AGRICULTURAL BURNING SCORE
# ============================================================

def calculate_agricultural_burning_score(
    proximity_signal: float,
    agricultural_land_signal: float,
    seasonal_signal: float,
    frequency_signal: float = 0.0,
    proximity_weight: float = 0.30,
    land_weight: float = 0.30,
    seasonal_weight: float = 0.25,
    frequency_weight: float = 0.15,
) -> float:
    """
    Calculate agricultural-burning contextual score.

    All input signals must be normalized to [0, 1].

    Default weights:
        proximity = 30%
        agricultural land = 30%
        seasonality = 25%
        historical frequency = 15%
    """

    proximity = validate_fraction(
        proximity_signal,
        "proximity_signal",
    )

    land = validate_fraction(
        agricultural_land_signal,
        "agricultural_land_signal",
    )

    seasonal = validate_fraction(
        seasonal_signal,
        "seasonal_signal",
    )

    frequency = validate_fraction(
        frequency_signal,
        "frequency_signal",
    )

    weights = [
        float(proximity_weight),
        float(land_weight),
        float(seasonal_weight),
        float(frequency_weight),
    ]

    if any(
        not np.isfinite(weight)
        for weight in weights
    ):
        raise ValueError(
            "All weights must be finite."
        )

    if any(
        weight < 0
        for weight in weights
    ):
        raise ValueError(
            "Weights cannot be negative."
        )

    total_weight = sum(weights)

    if total_weight <= 0:
        raise ValueError(
            "At least one weight must be greater than 0."
        )

    normalized_weights = [
        weight / total_weight
        for weight in weights
    ]

    score = (
        proximity * normalized_weights[0]
        + land * normalized_weights[1]
        + seasonal * normalized_weights[2]
        + frequency * normalized_weights[3]
    )

    return float(
        np.clip(
            score,
            0.0,
            1.0,
        )
    )


# ============================================================
# RISK / CONTEXT CATEGORY
# ============================================================

def classify_agricultural_burning_context(
    score: float,
) -> str:
    """
    Classify agricultural-burning contextual strength.

    Categories:
        low
        moderate
        high
        strong
    """

    score = validate_fraction(
        score,
        "agricultural_burning_score",
    )

    if score >= 0.80:
        return "strong"

    if score >= 0.60:
        return "high"

    if score >= 0.35:
        return "moderate"

    return "low"


# ============================================================
# DATAFRAME FEATURES
# ============================================================

def build_agricultural_burning_features(
    data: pd.DataFrame,
    distance_column: str = (
        "distance_to_agricultural_land_km"
    ),
    agricultural_fraction_column: str = (
        "agricultural_fraction"
    ),
    month_column: str = "month",
    frequency_column: str = (
        "agricultural_burning_events"
    ),
) -> pd.DataFrame:
    """
    Build agricultural-burning contextual features.
    """

    if not isinstance(
        data,
        pd.DataFrame,
    ):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    required_columns = [
        distance_column,
        agricultural_fraction_column,
        month_column,
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    result = data.copy()

    result[
        "distance_to_agricultural_land_km"
    ] = pd.to_numeric(
        result[distance_column],
        errors="coerce",
    )

    result[
        "agricultural_fraction"
    ] = pd.to_numeric(
        result[
            agricultural_fraction_column
        ],
        errors="coerce",
    )

    result["month"] = pd.to_numeric(
        result[month_column],
        errors="coerce",
    )

    if (
        result[
            "distance_to_agricultural_land_km"
        ].isna().any()
    ):
        raise ValueError(
            "Distance to agricultural land "
            "contains invalid values."
        )

    if (
        result["agricultural_fraction"]
        .isna()
        .any()
    ):
        raise ValueError(
            "Agricultural fraction "
            "contains invalid values."
        )

    if (
        result["month"]
        .isna()
        .any()
    ):
        raise ValueError(
            "Month contains invalid values."
        )

    if (
        result[
            "distance_to_agricultural_land_km"
        ] < 0
    ).any():
        raise ValueError(
            "Agricultural distance cannot "
            "be negative."
        )

    if (
        result["agricultural_fraction"] < 0
    ).any() or (
        result["agricultural_fraction"] > 1
    ).any():
        raise ValueError(
            "Agricultural fraction must "
            "be between 0 and 1."
        )

    if (
        result["month"] < 1
    ).any() or (
        result["month"] > 12
    ).any():
        raise ValueError(
            "Month must be between 1 and 12."
        )

    if frequency_column in result.columns:

        result[
            "agricultural_burning_events"
        ] = pd.to_numeric(
            result[frequency_column],
            errors="coerce",
        )

        if (
            result[
                "agricultural_burning_events"
            ].isna().any()
        ):
            raise ValueError(
                "Agricultural burning frequency "
                "contains invalid values."
            )

        if (
            result[
                "agricultural_burning_events"
            ] < 0
        ).any():
            raise ValueError(
                "Agricultural burning events "
                "cannot be negative."
            )

    else:

        result[
            "agricultural_burning_events"
        ] = 0.0

    result[
        "agricultural_proximity_signal"
    ] = result[
        "distance_to_agricultural_land_km"
    ].apply(
        calculate_agricultural_proximity_signal
    )

    result[
        "agricultural_land_signal"
    ] = result[
        "agricultural_fraction"
    ].apply(
        calculate_agricultural_land_signal
    )

    result[
        "seasonal_burning_signal"
    ] = result[
        "month"
    ].astype(int).apply(
        calculate_seasonal_burning_signal
    )

    result[
        "burning_frequency_signal"
    ] = result[
        "agricultural_burning_events"
    ].apply(
        calculate_burning_frequency_signal
    )

    result[
        "agricultural_burning_score"
    ] = result.apply(
        lambda row:
            calculate_agricultural_burning_score(
                proximity_signal=row[
                    "agricultural_proximity_signal"
                ],
                agricultural_land_signal=row[
                    "agricultural_land_signal"
                ],
                seasonal_signal=row[
                    "seasonal_burning_signal"
                ],
                frequency_signal=row[
                    "burning_frequency_signal"
                ],
            ),
        axis=1,
    )

    result[
        "agricultural_burning_context"
    ] = result[
        "agricultural_burning_score"
    ].apply(
        classify_agricultural_burning_context
    )

    return result


def add_agricultural_burning_context(
    events: pd.DataFrame,
    distance_column: str = (
        "distance_to_agricultural_land_km"
    ),
    agricultural_fraction_column: str = (
        "agricultural_fraction"
    ),
    month_column: str = "month",
    frequency_column: str = (
        "agricultural_burning_events"
    ),
) -> pd.DataFrame:
    """Convenience wrapper for agricultural-burning context."""

    return build_agricultural_burning_features(
        events,
        distance_column=distance_column,
        agricultural_fraction_column=(
            agricultural_fraction_column
        ),
        month_column=month_column,
        frequency_column=frequency_column,
    )


__all__ = [
    "validate_fraction",
    "validate_distance_km",
    "calculate_agricultural_proximity_signal",
    "calculate_agricultural_land_signal",
    "calculate_seasonal_burning_signal",
    "calculate_burning_frequency_signal",
    "calculate_agricultural_burning_score",
    "classify_agricultural_burning_context",
    "build_agricultural_burning_features",
    "add_agricultural_burning_context",
]