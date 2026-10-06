"""
Humidity context utilities for Group 2.

Calculates humidity-derived environmental features for thermal events:
- relative humidity validation
- humidity anomaly
- dryness signal
- low-humidity risk
- event-level humidity features
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def validate_humidity(
    relative_humidity: float,
) -> float:
    """Validate relative humidity as a percentage."""

    value = float(relative_humidity)

    if not np.isfinite(value):
        raise ValueError(
            "relative_humidity must be finite."
        )

    if not 0 <= value <= 100:
        raise ValueError(
            "relative_humidity must be between 0 and 100."
        )

    return value


def calculate_humidity_anomaly(
    relative_humidity: float,
    baseline_relative_humidity: float,
) -> float:
    """
    Calculate humidity anomaly relative to baseline.

    Negative values indicate drier-than-normal conditions.
    """

    humidity = validate_humidity(
        relative_humidity
    )

    baseline = validate_humidity(
        baseline_relative_humidity
    )

    return float(
        humidity - baseline
    )


def calculate_dryness_signal(
    relative_humidity: float,
) -> float:
    """
    Calculate normalized dryness signal.

    0 = very humid / low dryness
    1 = very dry
    """

    humidity = validate_humidity(
        relative_humidity
    )

    # 80% RH -> 0
    # 20% RH -> 1
    signal = (
        80.0 - humidity
    ) / 60.0

    return float(
        np.clip(
            signal,
            0.0,
            1.0,
        )
    )


def calculate_humidity_percentile(
    relative_humidity: float,
    historical_humidity: pd.Series,
) -> float:
    """
    Calculate empirical humidity percentile.

    Higher percentile means more humid relative to history.
    """

    humidity = validate_humidity(
        relative_humidity
    )

    history = pd.to_numeric(
        historical_humidity,
        errors="coerce",
    ).dropna()

    if history.empty:
        return np.nan

    values = history.to_numpy(
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    percentile = (
        np.sum(values <= humidity)
        / len(values)
        * 100.0
    )

    return float(
        np.clip(
            percentile,
            0.0,
            100.0,
        )
    )


def calculate_dryness_anomaly_signal(
    relative_humidity: float,
    baseline_relative_humidity: Optional[float] = None,
) -> float:
    """
    Calculate dryness signal using absolute humidity
    and optional baseline anomaly.
    """

    humidity = validate_humidity(
        relative_humidity
    )

    absolute_dryness = calculate_dryness_signal(
        humidity
    )

    signals = [
        absolute_dryness
    ]

    if baseline_relative_humidity is not None:

        anomaly = calculate_humidity_anomaly(
            humidity,
            baseline_relative_humidity,
        )

        # Negative anomaly = drier than baseline.
        anomaly_signal = np.clip(
            (-anomaly + 2.0) / 22.0,
            0.0,
            1.0,
        )

        signals.append(
            anomaly_signal
        )

    return float(
        np.mean(signals)
    )


def classify_humidity_risk(
    relative_humidity: float,
    anomaly: Optional[float] = None,
) -> str:
    """
    Classify humidity-related environmental risk.

    Categories:
        low
        moderate
        high
        extreme
    """

    humidity = validate_humidity(
        relative_humidity
    )

    score = 0.0

    # Lower humidity means greater dryness risk.
    if humidity <= 20:
        score += 3.0
    elif humidity <= 30:
        score += 2.0
    elif humidity <= 40:
        score += 1.0

    if anomaly is not None:

        anomaly_value = float(
            anomaly
        )

        # Negative anomaly means unusually dry.
        if anomaly_value <= -15:
            score += 3.0
        elif anomaly_value <= -10:
            score += 2.0
        elif anomaly_value <= -5:
            score += 1.0

    if score >= 5:
        return "extreme"

    if score >= 3:
        return "high"

    if score >= 1:
        return "moderate"

    return "low"


def build_humidity_features(
    data: pd.DataFrame,
    humidity_column: str = "relative_humidity",
    baseline_column: Optional[str] = (
        "baseline_relative_humidity"
    ),
) -> pd.DataFrame:
    """Build humidity-derived features."""

    if not isinstance(
        data,
        pd.DataFrame,
    ):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    if humidity_column not in data.columns:
        raise ValueError(
            f"Missing column: {humidity_column}"
        )

    result = data.copy()

    result["relative_humidity"] = pd.to_numeric(
        result[humidity_column],
        errors="coerce",
    )

    if result["relative_humidity"].isna().any():
        raise ValueError(
            "humidity data contains invalid values."
        )

    if (
        (result["relative_humidity"] < 0)
        | (result["relative_humidity"] > 100)
    ).any():
        raise ValueError(
            "relative_humidity must be between 0 and 100."
        )

    result["humidity_anomaly"] = np.nan
    result["dryness_signal"] = np.nan
    result["humidity_risk_category"] = "low"

    if (
        baseline_column is not None
        and baseline_column in result.columns
    ):

        baseline = pd.to_numeric(
            result[baseline_column],
            errors="coerce",
        )

        result["humidity_anomaly"] = (
            result["relative_humidity"]
            - baseline
        )

    for index in result.index:

        anomaly = result.loc[
            index,
            "humidity_anomaly",
        ]

        anomaly_value = (
            None
            if pd.isna(anomaly)
            else float(anomaly)
        )

        result.loc[
            index,
            "dryness_signal",
        ] = calculate_dryness_anomaly_signal(
            relative_humidity=float(
                result.loc[
                    index,
                    "relative_humidity",
                ]
            ),
            baseline_relative_humidity=(
                float(
                    result.loc[
                        index,
                        baseline_column,
                    ]
                )
                if (
                    baseline_column is not None
                    and baseline_column in result.columns
                    and pd.notna(
                        result.loc[
                            index,
                            baseline_column,
                        ]
                    )
                )
                else None
            ),
        )

        result.loc[
            index,
            "humidity_risk_category",
        ] = classify_humidity_risk(
            relative_humidity=float(
                result.loc[
                    index,
                    "relative_humidity",
                ]
            ),
            anomaly=anomaly_value,
        )

    return result


def add_humidity_context(
    events: pd.DataFrame,
    humidity_column: str = "relative_humidity",
    baseline_column: Optional[str] = None,
) -> pd.DataFrame:
    """Convenience wrapper for humidity feature generation."""

    return build_humidity_features(
        events,
        humidity_column=humidity_column,
        baseline_column=baseline_column,
    )


__all__ = [
    "validate_humidity",
    "calculate_humidity_anomaly",
    "calculate_dryness_signal",
    "calculate_humidity_percentile",
    "calculate_dryness_anomaly_signal",
    "classify_humidity_risk",
    "build_humidity_features",
    "add_humidity_context",
]