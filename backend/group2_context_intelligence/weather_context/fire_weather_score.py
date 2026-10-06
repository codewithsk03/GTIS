"""
Fire-weather scoring utilities for Group 2.

Combines environmental weather signals into a deterministic
fire-weather context score.

Inputs:
- temperature / heat signal
- humidity / dryness signal
- precipitation / rainfall deficit signal
- wind / fire-spread signal

Outputs:
- component scores
- weighted fire-weather score
- normalized fire-weather index
- risk category

This module provides contextual evidence only. It does not
classify a thermal anomaly as an industrial fire.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ============================================================
# VALIDATION
# ============================================================

def validate_component_score(
    value: float,
    name: str = "component_score",
) -> float:
    """Validate a normalized component score between 0 and 1."""

    score = float(value)

    if not np.isfinite(score):
        raise ValueError(
            f"{name} must be finite."
        )

    if not 0.0 <= score <= 1.0:
        raise ValueError(
            f"{name} must be between 0 and 1."
        )

    return score


def validate_weights(
    temperature_weight: float,
    humidity_weight: float,
    precipitation_weight: float,
    wind_weight: float,
) -> tuple[float, float, float, float]:
    """Validate and normalize fire-weather component weights."""

    weights = [
        float(temperature_weight),
        float(humidity_weight),
        float(precipitation_weight),
        float(wind_weight),
    ]

    if not all(
        np.isfinite(weight)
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

    total = sum(weights)

    if total <= 0:
        raise ValueError(
            "At least one weight must be greater than 0."
        )

    return tuple(
        weight / total
        for weight in weights
    )


# ============================================================
# COMPONENT NORMALIZATION
# ============================================================

def calculate_temperature_component(
    heat_signal: float,
) -> float:
    """Convert heat signal into fire-weather component."""

    return validate_component_score(
        heat_signal,
        "heat_signal",
    )


def calculate_humidity_component(
    dryness_signal: float,
) -> float:
    """Convert humidity dryness signal into fire-weather component."""

    return validate_component_score(
        dryness_signal,
        "dryness_signal",
    )


def calculate_precipitation_component(
    rainfall_deficit_signal: float,
) -> float:
    """
    Convert rainfall-deficit signal into fire-weather component.

    Higher values mean drier recent conditions.
    """

    return validate_component_score(
        rainfall_deficit_signal,
        "rainfall_deficit_signal",
    )


def calculate_wind_component(
    fire_spread_signal: float,
) -> float:
    """Convert wind spread signal into fire-weather component."""

    return validate_component_score(
        fire_spread_signal,
        "fire_spread_signal",
    )


# ============================================================
# COMPOSITE SCORE
# ============================================================

def calculate_fire_weather_score(
    heat_signal: float,
    dryness_signal: float,
    rainfall_deficit_signal: float,
    fire_spread_signal: float,
    temperature_weight: float = 0.30,
    humidity_weight: float = 0.25,
    precipitation_weight: float = 0.20,
    wind_weight: float = 0.25,
) -> float:
    """
    Calculate weighted fire-weather score.

    All component inputs must be normalized to [0, 1].

    Default weights:
        temperature   = 30%
        humidity      = 25%
        precipitation = 20%
        wind          = 25%

    Returns:
        Score in [0, 1].
    """

    temperature = calculate_temperature_component(
        heat_signal
    )

    humidity = calculate_humidity_component(
        dryness_signal
    )

    precipitation = calculate_precipitation_component(
        rainfall_deficit_signal
    )

    wind = calculate_wind_component(
        fire_spread_signal
    )

    (
        wt,
        wh,
        wp,
        ww,
    ) = validate_weights(
        temperature_weight,
        humidity_weight,
        precipitation_weight,
        wind_weight,
    )

    score = (
        temperature * wt
        + humidity * wh
        + precipitation * wp
        + wind * ww
    )

    return float(
        np.clip(
            score,
            0.0,
            1.0,
        )
    )


# ============================================================
# RISK CATEGORY
# ============================================================

def classify_fire_weather_risk(
    fire_weather_score: float,
) -> str:
    """
    Classify composite fire-weather conditions.

    Categories:
        low
        moderate
        high
        extreme
    """

    score = validate_component_score(
        fire_weather_score,
        "fire_weather_score",
    )

    if score >= 0.80:
        return "extreme"

    if score >= 0.60:
        return "high"

    if score >= 0.35:
        return "moderate"

    return "low"


# ============================================================
# COMPONENT CONTRIBUTIONS
# ============================================================

def calculate_component_contributions(
    heat_signal: float,
    dryness_signal: float,
    rainfall_deficit_signal: float,
    fire_spread_signal: float,
    temperature_weight: float = 0.30,
    humidity_weight: float = 0.25,
    precipitation_weight: float = 0.20,
    wind_weight: float = 0.25,
) -> dict[str, float]:
    """Calculate weighted contribution of each component."""

    temperature = calculate_temperature_component(
        heat_signal
    )

    humidity = calculate_humidity_component(
        dryness_signal
    )

    precipitation = calculate_precipitation_component(
        rainfall_deficit_signal
    )

    wind = calculate_wind_component(
        fire_spread_signal
    )

    (
        wt,
        wh,
        wp,
        ww,
    ) = validate_weights(
        temperature_weight,
        humidity_weight,
        precipitation_weight,
        wind_weight,
    )

    return {
        "temperature_contribution": float(
            temperature * wt
        ),
        "humidity_contribution": float(
            humidity * wh
        ),
        "precipitation_contribution": float(
            precipitation * wp
        ),
        "wind_contribution": float(
            wind * ww
        ),
    }


# ============================================================
# DATAFRAME FEATURES
# ============================================================

def build_fire_weather_features(
    data: pd.DataFrame,
    heat_column: str = "heat_signal",
    dryness_column: str = "dryness_signal",
    precipitation_column: str = (
        "rainfall_deficit_signal"
    ),
    wind_column: str = "fire_spread_signal",
) -> pd.DataFrame:
    """
    Build fire-weather features for event-level data.
    """

    if not isinstance(
        data,
        pd.DataFrame,
    ):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    required_columns = [
        heat_column,
        dryness_column,
        precipitation_column,
        wind_column,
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

    result["heat_signal"] = pd.to_numeric(
        result[heat_column],
        errors="coerce",
    )

    result["dryness_signal"] = pd.to_numeric(
        result[dryness_column],
        errors="coerce",
    )

    result["rainfall_deficit_signal"] = (
        pd.to_numeric(
            result[precipitation_column],
            errors="coerce",
        )
    )

    result["fire_spread_signal"] = pd.to_numeric(
        result[wind_column],
        errors="coerce",
    )

    component_columns = [
        "heat_signal",
        "dryness_signal",
        "rainfall_deficit_signal",
        "fire_spread_signal",
    ]

    for column in component_columns:

        if result[column].isna().any():
            raise ValueError(
                f"{column} contains invalid values."
            )

        if (
            result[column] < 0
        ).any() or (
            result[column] > 1
        ).any():
            raise ValueError(
                f"{column} must contain values "
                "between 0 and 1."
            )

    result["fire_weather_score"] = (
        result.apply(
            lambda row:
                calculate_fire_weather_score(
                    heat_signal=row[
                        "heat_signal"
                    ],
                    dryness_signal=row[
                        "dryness_signal"
                    ],
                    rainfall_deficit_signal=row[
                        "rainfall_deficit_signal"
                    ],
                    fire_spread_signal=row[
                        "fire_spread_signal"
                    ],
                ),
            axis=1,
        )
    )

    result["fire_weather_risk_category"] = (
        result["fire_weather_score"]
        .apply(
            classify_fire_weather_risk
        )
    )

    return result


def add_fire_weather_context(
    events: pd.DataFrame,
    heat_column: str = "heat_signal",
    dryness_column: str = "dryness_signal",
    precipitation_column: str = (
        "rainfall_deficit_signal"
    ),
    wind_column: str = "fire_spread_signal",
) -> pd.DataFrame:
    """Convenience wrapper for fire-weather features."""

    return build_fire_weather_features(
        events,
        heat_column=heat_column,
        dryness_column=dryness_column,
        precipitation_column=precipitation_column,
        wind_column=wind_column,
    )


__all__ = [
    "validate_component_score",
    "validate_weights",
    "calculate_temperature_component",
    "calculate_humidity_component",
    "calculate_precipitation_component",
    "calculate_wind_component",
    "calculate_fire_weather_score",
    "classify_fire_weather_risk",
    "calculate_component_contributions",
    "build_fire_weather_features",
    "add_fire_weather_context",
]