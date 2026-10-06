"""
Wind context utilities for Group 2.

Calculates wind-derived environmental features for thermal events:
- wind speed validation
- wind direction validation
- wind speed anomaly
- wind intensity signal
- fire-spread potential
- directional consistency
- event-level wind features

Wind is treated as contextual evidence. It does not by itself
determine whether a thermal anomaly is an industrial fire.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ============================================================
# VALIDATION
# ============================================================

def validate_wind_speed(
    wind_speed_mps: float,
) -> float:
    """Validate wind speed in metres per second."""

    value = float(wind_speed_mps)

    if not np.isfinite(value):
        raise ValueError(
            "wind_speed_mps must be finite."
        )

    if value < 0:
        raise ValueError(
            "wind_speed_mps cannot be negative."
        )

    return value


def validate_wind_direction(
    wind_direction_deg: float,
) -> float:
    """
    Validate and normalize wind direction.

    Direction convention:
        0°   = North
        90°  = East
        180° = South
        270° = West
    """

    value = float(wind_direction_deg)

    if not np.isfinite(value):
        raise ValueError(
            "wind_direction_deg must be finite."
        )

    return float(value % 360.0)


# ============================================================
# WIND SPEED FEATURES
# ============================================================

def calculate_wind_speed_anomaly(
    wind_speed_mps: float,
    baseline_wind_speed_mps: float,
) -> float:
    """
    Calculate wind-speed anomaly relative to baseline.

    Positive values indicate stronger-than-normal wind.
    """

    wind_speed = validate_wind_speed(
        wind_speed_mps
    )

    baseline = validate_wind_speed(
        baseline_wind_speed_mps
    )

    return float(
        wind_speed - baseline
    )


def calculate_wind_intensity_signal(
    wind_speed_mps: float,
    low_threshold_mps: float = 2.0,
    high_threshold_mps: float = 15.0,
) -> float:
    """
    Normalize wind intensity between 0 and 1.

    0 = weak wind
    1 = strong wind
    """

    wind_speed = validate_wind_speed(
        wind_speed_mps
    )

    if low_threshold_mps < 0:
        raise ValueError(
            "low_threshold_mps cannot be negative."
        )

    if high_threshold_mps <= low_threshold_mps:
        raise ValueError(
            "high_threshold_mps must be greater "
            "than low_threshold_mps."
        )

    signal = (
        wind_speed - low_threshold_mps
    ) / (
        high_threshold_mps - low_threshold_mps
    )

    return float(
        np.clip(
            signal,
            0.0,
            1.0,
        )
    )


def calculate_fire_spread_signal(
    wind_speed_mps: float,
    baseline_wind_speed_mps: Optional[float] = None,
) -> float:
    """
    Calculate a wind-driven fire-spread potential signal.

    Higher wind speed produces a stronger spread signal.

    If a baseline is supplied, stronger-than-normal wind
    contributes additional spread potential.
    """

    wind_speed = validate_wind_speed(
        wind_speed_mps
    )

    absolute_signal = (
        calculate_wind_intensity_signal(
            wind_speed,
            low_threshold_mps=1.0,
            high_threshold_mps=15.0,
        )
    )

    signals = [
        absolute_signal
    ]

    if baseline_wind_speed_mps is not None:

        baseline = validate_wind_speed(
            baseline_wind_speed_mps
        )

        if baseline == 0:
            anomaly_signal = (
                1.0
                if wind_speed > 0
                else 0.0
            )
        else:
            anomaly_ratio = (
                wind_speed - baseline
            ) / baseline

            anomaly_signal = np.clip(
                anomaly_ratio,
                0.0,
                1.0,
            )

        signals.append(
            float(anomaly_signal)
        )

    return float(
        np.mean(signals)
    )


# ============================================================
# WIND DIRECTION
# ============================================================

def calculate_direction_difference(
    direction_a_deg: float,
    direction_b_deg: float,
) -> float:
    """
    Calculate the smallest angular difference.

    Result is between 0° and 180°.
    """

    a = validate_wind_direction(
        direction_a_deg
    )

    b = validate_wind_direction(
        direction_b_deg
    )

    difference = abs(a - b)

    return float(
        min(
            difference,
            360.0 - difference,
        )
    )


def calculate_directional_consistency(
    directions_deg: pd.Series,
) -> float:
    """
    Calculate circular directional consistency.

    Returns:
        0 = highly variable direction
        1 = highly consistent direction
    """

    values = pd.to_numeric(
        directions_deg,
        errors="coerce",
    ).dropna()

    if values.empty:
        return np.nan

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    radians = np.deg2rad(
        values.to_numpy(
            dtype=float
        )
    )

    resultant = np.sqrt(
        np.mean(
            np.cos(radians)
        ) ** 2
        +
        np.mean(
            np.sin(radians)
        ) ** 2
    )

    return float(
        np.clip(
            resultant,
            0.0,
            1.0,
        )
    )


def calculate_mean_wind_direction(
    directions_deg: pd.Series,
) -> float:
    """
    Calculate circular mean wind direction.
    """

    values = pd.to_numeric(
        directions_deg,
        errors="coerce",
    ).dropna()

    if values.empty:
        return np.nan

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    radians = np.deg2rad(
        values.to_numpy(
            dtype=float
        )
    )

    sin_mean = np.mean(
        np.sin(radians)
    )

    cos_mean = np.mean(
        np.cos(radians)
    )

    direction = np.rad2deg(
        np.arctan2(
            sin_mean,
            cos_mean,
        )
    )

    return float(
        direction % 360.0
    )


# ============================================================
# WIND RISK
# ============================================================

def classify_wind_risk(
    wind_speed_mps: float,
    wind_anomaly_mps: Optional[float] = None,
) -> str:
    """
    Classify wind-driven fire-spread potential.

    Categories:
        low
        moderate
        high
        extreme
    """

    wind_speed = validate_wind_speed(
        wind_speed_mps
    )

    score = 0.0

    if wind_speed >= 15.0:
        score += 3.0
    elif wind_speed >= 10.0:
        score += 2.0
    elif wind_speed >= 5.0:
        score += 1.0

    if wind_anomaly_mps is not None:

        anomaly = float(
            wind_anomaly_mps
        )

        if anomaly >= 8.0:
            score += 3.0
        elif anomaly >= 5.0:
            score += 2.0
        elif anomaly > 0:
            score += 1.0

    if score >= 5:
        return "extreme"

    if score >= 3:
        return "high"

    if score >= 1:
        return "moderate"

    return "low"


# ============================================================
# DATAFRAME FEATURES
# ============================================================

def build_wind_features(
    data: pd.DataFrame,
    wind_speed_column: str = "wind_speed_mps",
    wind_direction_column: str = "wind_direction_deg",
    baseline_column: Optional[str] = (
        "baseline_wind_speed_mps"
    ),
) -> pd.DataFrame:
    """
    Build wind-derived event features.
    """

    if not isinstance(
        data,
        pd.DataFrame,
    ):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    if wind_speed_column not in data.columns:
        raise ValueError(
            f"Missing column: {wind_speed_column}"
        )

    if wind_direction_column not in data.columns:
        raise ValueError(
            f"Missing column: {wind_direction_column}"
        )

    result = data.copy()

    result["wind_speed_mps"] = pd.to_numeric(
        result[wind_speed_column],
        errors="coerce",
    )

    result["wind_direction_deg"] = pd.to_numeric(
        result[wind_direction_column],
        errors="coerce",
    )

    if result["wind_speed_mps"].isna().any():
        raise ValueError(
            "wind speed contains invalid values."
        )

    if result["wind_direction_deg"].isna().any():
        raise ValueError(
            "wind direction contains invalid values."
        )

    if (
        result["wind_speed_mps"] < 0
    ).any():
        raise ValueError(
            "wind speed cannot be negative."
        )

    result["wind_direction_deg"] = (
        result["wind_direction_deg"]
        % 360.0
    )

    result["wind_speed_anomaly_mps"] = np.nan
    result["wind_intensity_signal"] = np.nan
    result["fire_spread_signal"] = np.nan
    result["wind_risk_category"] = "low"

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
                "baseline wind speed contains "
                "invalid values."
            )

        if (baseline < 0).any():
            raise ValueError(
                "baseline wind speed cannot "
                "be negative."
            )

        result["wind_speed_anomaly_mps"] = (
            result["wind_speed_mps"]
            - baseline
        )

    for index in result.index:

        wind_speed = float(
            result.loc[
                index,
                "wind_speed_mps",
            ]
        )

        anomaly = result.loc[
            index,
            "wind_speed_anomaly_mps",
        ]

        anomaly_value = (
            None
            if pd.isna(anomaly)
            else float(anomaly)
        )

        baseline_value = None

        if (
            baseline_column is not None
            and baseline_column in result.columns
        ):
            baseline_value = float(
                result.loc[
                    index,
                    baseline_column,
                ]
            )

        result.loc[
            index,
            "wind_intensity_signal",
        ] = calculate_wind_intensity_signal(
            wind_speed
        )

        result.loc[
            index,
            "fire_spread_signal",
        ] = calculate_fire_spread_signal(
            wind_speed_mps=wind_speed,
            baseline_wind_speed_mps=baseline_value,
        )

        result.loc[
            index,
            "wind_risk_category",
        ] = classify_wind_risk(
            wind_speed_mps=wind_speed,
            wind_anomaly_mps=anomaly_value,
        )

    return result


def add_wind_context(
    events: pd.DataFrame,
    wind_speed_column: str = "wind_speed_mps",
    wind_direction_column: str = "wind_direction_deg",
    baseline_column: Optional[str] = None,
) -> pd.DataFrame:
    """Convenience wrapper for wind features."""

    return build_wind_features(
        events,
        wind_speed_column=wind_speed_column,
        wind_direction_column=wind_direction_column,
        baseline_column=baseline_column,
    )


__all__ = [
    "validate_wind_speed",
    "validate_wind_direction",
    "calculate_wind_speed_anomaly",
    "calculate_wind_intensity_signal",
    "calculate_fire_spread_signal",
    "calculate_direction_difference",
    "calculate_directional_consistency",
    "calculate_mean_wind_direction",
    "classify_wind_risk",
    "build_wind_features",
    "add_wind_context",
]