"""
Burned-area context utilities for Group 2.

Provides deterministic contextual features for identifying whether
a thermal event is associated with previously burned terrain.

Features:
- burned-area fraction
- burned-area proximity signal
- recent burned-area signal
- burned-area anomaly
- composite burned-area evidence score
- event-level burned-area context

This module provides contextual evidence only. It does not
confirm that a thermal anomaly is a wildfire.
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
    """Validate a normalized fraction between 0 and 1."""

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


def validate_area_km2(
    area_km2: float,
    name: str = "area_km2",
) -> float:
    """Validate a non-negative area in square kilometres."""

    value = float(area_km2)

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
# BURNED AREA FRACTION
# ============================================================

def calculate_burned_area_fraction(
    burned_area_km2: float,
    reference_area_km2: float,
) -> float:
    """
    Calculate burned-area fraction within a reference area.

    Returns:
        0 = no burned area
        1 = entire reference area burned

    Values are clipped to [0, 1].
    """

    burned_area = validate_area_km2(
        burned_area_km2,
        "burned_area_km2",
    )

    reference_area = validate_area_km2(
        reference_area_km2,
        "reference_area_km2",
    )

    if reference_area == 0:
        if burned_area == 0:
            return 0.0

        raise ValueError(
            "reference_area_km2 cannot be zero "
            "when burned area is greater than zero."
        )

    return float(
        np.clip(
            burned_area / reference_area,
            0.0,
            1.0,
        )
    )


# ============================================================
# PROXIMITY SIGNAL
# ============================================================

def calculate_burned_area_proximity_signal(
    distance_to_burned_area_km: float,
    near_distance_km: float = 1.0,
    far_distance_km: float = 10.0,
) -> float:
    """
    Calculate proximity of a thermal event to burned area.

    Returns:
        1 = very close
        0 = sufficiently far away
    """

    distance = validate_distance_km(
        distance_to_burned_area_km,
        "distance_to_burned_area_km",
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

    if distance <= near_distance_km:
        return 1.0

    if distance >= far_distance_km:
        return 0.0

    signal = (
        far_distance_km - distance
    ) / (
        far_distance_km - near_distance_km
    )

    return float(
        np.clip(
            signal,
            0.0,
            1.0,
        )
    )


# ============================================================
# RECENCY SIGNAL
# ============================================================

def calculate_burned_area_recency_signal(
    days_since_burn: float,
    recent_days: float = 30.0,
    stale_days: float = 365.0,
) -> float:
    """
    Calculate burned-area recency signal.

    Returns:
        1 = very recent burn
        0 = old/stale burn

    The signal decreases linearly between recent_days
    and stale_days.
    """

    days = float(
        days_since_burn
    )

    if not np.isfinite(days):
        raise ValueError(
            "days_since_burn must be finite."
        )

    if days < 0:
        raise ValueError(
            "days_since_burn cannot be negative."
        )

    if recent_days < 0:
        raise ValueError(
            "recent_days cannot be negative."
        )

    if stale_days <= recent_days:
        raise ValueError(
            "stale_days must be greater than recent_days."
        )

    if days <= recent_days:
        return 1.0

    if days >= stale_days:
        return 0.0

    signal = (
        stale_days - days
    ) / (
        stale_days - recent_days
    )

    return float(
        np.clip(
            signal,
            0.0,
            1.0,
        )
    )


# ============================================================
# BURNED AREA ANOMALY
# ============================================================

def calculate_burned_area_anomaly(
    burned_area_fraction: float,
    baseline_burned_area_fraction: float,
) -> float:
    """
    Calculate burned-area fraction anomaly.

    Positive values indicate more burned area
    than the historical baseline.
    """

    current = validate_fraction(
        burned_area_fraction,
        "burned_area_fraction",
    )

    baseline = validate_fraction(
        baseline_burned_area_fraction,
        "baseline_burned_area_fraction",
    )

    return float(
        current - baseline
    )


# ============================================================
# BURNED AREA INTENSITY
# ============================================================

def calculate_burned_area_signal(
    burned_area_fraction: float,
) -> float:
    """
    Convert burned-area fraction into a normalized signal.
    """

    return validate_fraction(
        burned_area_fraction,
        "burned_area_fraction",
    )


# ============================================================
# COMPOSITE SCORE
# ============================================================

def calculate_burned_area_evidence_score(
    burned_area_signal: float,
    proximity_signal: float,
    recency_signal: float,
    anomaly_signal: float = 0.0,
    burned_area_weight: float = 0.30,
    proximity_weight: float = 0.25,
    recency_weight: float = 0.25,
    anomaly_weight: float = 0.20,
) -> float:
    """
    Calculate composite burned-area evidence score.

    All input signals must be normalized to [0, 1].

    anomaly_signal should represent positive burned-area
    anomaly evidence and therefore should also be normalized
    to [0, 1].
    """

    burned_area = validate_fraction(
        burned_area_signal,
        "burned_area_signal",
    )

    proximity = validate_fraction(
        proximity_signal,
        "proximity_signal",
    )

    recency = validate_fraction(
        recency_signal,
        "recency_signal",
    )

    anomaly = validate_fraction(
        anomaly_signal,
        "anomaly_signal",
    )

    weights = [
        float(burned_area_weight),
        float(proximity_weight),
        float(recency_weight),
        float(anomaly_weight),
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
        burned_area * normalized_weights[0]
        + proximity * normalized_weights[1]
        + recency * normalized_weights[2]
        + anomaly * normalized_weights[3]
    )

    return float(
        np.clip(
            score,
            0.0,
            1.0,
        )
    )


# ============================================================
# CONTEXT CLASSIFICATION
# ============================================================

def classify_burned_area_context(
    score: float,
) -> str:
    """
    Classify burned-area contextual strength.

    Categories:
        low
        moderate
        high
        strong
    """

    score = validate_fraction(
        score,
        "burned_area_evidence_score",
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

def build_burned_area_features(
    data: pd.DataFrame,
    burned_area_fraction_column: str = (
        "burned_area_fraction"
    ),
    distance_column: str = (
        "distance_to_burned_area_km"
    ),
    days_since_burn_column: str = (
        "days_since_burn"
    ),
    baseline_column: Optional[str] = (
        "baseline_burned_area_fraction"
    ),
) -> pd.DataFrame:
    """
    Build burned-area contextual features.
    """

    if not isinstance(
        data,
        pd.DataFrame,
    ):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    required_columns = [
        burned_area_fraction_column,
        distance_column,
        days_since_burn_column,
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
        "burned_area_fraction"
    ] = pd.to_numeric(
        result[
            burned_area_fraction_column
        ],
        errors="coerce",
    )

    result[
        "distance_to_burned_area_km"
    ] = pd.to_numeric(
        result[distance_column],
        errors="coerce",
    )

    result[
        "days_since_burn"
    ] = pd.to_numeric(
        result[
            days_since_burn_column
        ],
        errors="coerce",
    )

    if (
        result[
            "burned_area_fraction"
        ].isna().any()
    ):
        raise ValueError(
            "burned area fraction contains "
            "invalid values."
        )

    if (
        result[
            "distance_to_burned_area_km"
        ].isna().any()
    ):
        raise ValueError(
            "burned area distance contains "
            "invalid values."
        )

    if (
        result[
            "days_since_burn"
        ].isna().any()
    ):
        raise ValueError(
            "days_since_burn contains "
            "invalid values."
        )

    if (
        result[
            "burned_area_fraction"
        ] < 0
    ).any() or (
        result[
            "burned_area_fraction"
        ] > 1
    ).any():
        raise ValueError(
            "burned_area_fraction must be "
            "between 0 and 1."
        )

    if (
        result[
            "distance_to_burned_area_km"
        ] < 0
    ).any():
        raise ValueError(
            "distance_to_burned_area_km "
            "cannot be negative."
        )

    if (
        result["days_since_burn"] < 0
    ).any():
        raise ValueError(
            "days_since_burn cannot be negative."
        )

    result[
        "burned_area_proximity_signal"
    ] = result[
        "distance_to_burned_area_km"
    ].apply(
        calculate_burned_area_proximity_signal
    )

    result[
        "burned_area_recency_signal"
    ] = result[
        "days_since_burn"
    ].apply(
        calculate_burned_area_recency_signal
    )

    result[
        "burned_area_signal"
    ] = result[
        "burned_area_fraction"
    ].apply(
        calculate_burned_area_signal
    )

    result[
        "burned_area_anomaly"
    ] = 0.0

    if (
        baseline_column is not None
        and baseline_column in result.columns
    ):

        baseline = pd.to_numeric(
            result[baseline_column],
            errors="coerce",
        )

        if baseline.isna().any():
            raise ValueError(
                "baseline burned area fraction "
                "contains invalid values."
            )

        if (
            baseline < 0
        ).any() or (
            baseline > 1
        ).any():
            raise ValueError(
                "baseline burned area fraction "
                "must be between 0 and 1."
            )

        result[
            "burned_area_anomaly"
        ] = (
            result[
                "burned_area_fraction"
            ]
            - baseline
        )

    # Convert only positive anomaly into a
    # normalized evidence signal.
    result[
        "burned_area_anomaly_signal"
    ] = np.clip(
        result[
            "burned_area_anomaly"
        ],
        0.0,
        1.0,
    )

    result[
        "burned_area_evidence_score"
    ] = result.apply(
        lambda row:
            calculate_burned_area_evidence_score(
                burned_area_signal=row[
                    "burned_area_signal"
                ],
                proximity_signal=row[
                    "burned_area_proximity_signal"
                ],
                recency_signal=row[
                    "burned_area_recency_signal"
                ],
                anomaly_signal=row[
                    "burned_area_anomaly_signal"
                ],
            ),
        axis=1,
    )

    result[
        "burned_area_context"
    ] = result[
        "burned_area_evidence_score"
    ].apply(
        classify_burned_area_context
    )

    return result


def add_burned_area_context(
    events: pd.DataFrame,
    burned_area_fraction_column: str = (
        "burned_area_fraction"
    ),
    distance_column: str = (
        "distance_to_burned_area_km"
    ),
    days_since_burn_column: str = (
        "days_since_burn"
    ),
    baseline_column: Optional[str] = (
        "baseline_burned_area_fraction"
    ),
) -> pd.DataFrame:
    """Convenience wrapper for burned-area context."""

    return build_burned_area_features(
        events,
        burned_area_fraction_column=(
            burned_area_fraction_column
        ),
        distance_column=distance_column,
        days_since_burn_column=(
            days_since_burn_column
        ),
        baseline_column=baseline_column,
    )


__all__ = [
    "validate_fraction",
    "validate_distance_km",
    "validate_area_km2",
    "calculate_burned_area_fraction",
    "calculate_burned_area_proximity_signal",
    "calculate_burned_area_recency_signal",
    "calculate_burned_area_anomaly",
    "calculate_burned_area_signal",
    "calculate_burned_area_evidence_score",
    "classify_burned_area_context",
    "build_burned_area_features",
    "add_burned_area_context",
]