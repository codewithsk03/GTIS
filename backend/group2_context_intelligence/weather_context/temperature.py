"""
Temperature context utilities for Group 2.

Calculates temperature-derived features for thermal events:
- temperature normalization
- heat anomaly
- temperature percentile
- heat stress signal
- temperature risk category
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def validate_temperature(
    temperature_c: float,
) -> float:
    """Validate and return a temperature in Celsius."""

    value = float(temperature_c)

    if not np.isfinite(value):
        raise ValueError(
            "temperature_c must be finite."
        )

    if value < -100 or value > 70:
        raise ValueError(
            "temperature_c is outside the supported range "
            "(-100 to 70 °C)."
        )

    return value


def calculate_temperature_anomaly(
    temperature_c: float,
    baseline_temperature_c: float,
) -> float:
    """
    Calculate temperature anomaly relative to a baseline.

    Positive values indicate warmer-than-normal conditions.
    """

    temperature = validate_temperature(
        temperature_c
    )

    baseline = validate_temperature(
        baseline_temperature_c
    )

    return float(
        temperature - baseline
    )


def calculate_temperature_percentile(
    temperature_c: float,
    historical_temperatures: pd.Series,
) -> float:
    """
    Calculate empirical percentile of current temperature
    against historical observations.
    """

    temperature = validate_temperature(
        temperature_c
    )

    history = pd.to_numeric(
        historical_temperatures,
        errors="coerce",
    ).dropna()

    if history.empty:
        return np.nan

    values = history.to_numpy(
        dtype=float
    )

    percentile = (
        np.sum(values <= temperature)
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


def calculate_heat_signal(
    temperature_c: float,
    baseline_temperature_c: Optional[float] = None,
    temperature_percentile: Optional[float] = None,
) -> float:
    """
    Calculate a normalized heat signal between 0 and 1.

    Signal combines:
    - absolute temperature
    - anomaly relative to baseline
    - historical percentile
    """

    temperature = validate_temperature(
        temperature_c
    )

    absolute_signal = np.clip(
        (temperature - 25.0) / 25.0,
        0.0,
        1.0,
    )

    signals = [
        absolute_signal
    ]

    if baseline_temperature_c is not None:

        anomaly = calculate_temperature_anomaly(
            temperature,
            baseline_temperature_c,
        )

        anomaly_signal = np.clip(
            (anomaly + 2.0) / 18.0,
            0.0,
            1.0,
        )

        signals.append(
            anomaly_signal
        )

    if temperature_percentile is not None:

        percentile = float(
            temperature_percentile
        )

        if not 0 <= percentile <= 100:
            raise ValueError(
                "temperature_percentile must be "
                "between 0 and 100."
            )

        percentile_signal = (
            percentile / 100.0
        )

        signals.append(
            percentile_signal
        )

    return float(
        np.mean(signals)
    )


def classify_temperature_risk(
    temperature_c: float,
    anomaly_c: Optional[float] = None,
    percentile: Optional[float] = None,
) -> str:
    """
    Classify temperature-related environmental risk.

    Categories:
        low
        moderate
        high
        extreme
    """

    temperature = validate_temperature(
        temperature_c
    )

    score = 0.0

    if temperature >= 40:
        score += 3.0
    elif temperature >= 35:
        score += 2.0
    elif temperature >= 30:
        score += 1.0

    if anomaly_c is not None:

        anomaly = float(
            anomaly_c
        )

        if anomaly >= 8:
            score += 3.0
        elif anomaly >= 5:
            score += 2.0
        elif anomaly >= 2:
            score += 1.0

    if percentile is not None:

        p = float(
            percentile
        )

        if not 0 <= p <= 100:
            raise ValueError(
                "percentile must be between 0 and 100."
            )

        if p >= 95:
            score += 3.0
        elif p >= 85:
            score += 2.0
        elif p >= 70:
            score += 1.0

    if score >= 6:
        return "extreme"

    if score >= 4:
        return "high"

    if score >= 2:
        return "moderate"

    return "low"


def build_temperature_features(
    data: pd.DataFrame,
    temperature_column: str = "temperature_c",
    baseline_column: Optional[str] = "baseline_temperature_c",
) -> pd.DataFrame:
    """
    Build temperature features for an event/weather DataFrame.
    """

    if not isinstance(
        data,
        pd.DataFrame,
    ):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    if temperature_column not in data.columns:
        raise ValueError(
            f"Missing column: {temperature_column}"
        )

    result = data.copy()

    result["temperature_c"] = pd.to_numeric(
        result[temperature_column],
        errors="coerce",
    )

    if result["temperature_c"].isna().any():
        raise ValueError(
            "temperature data contains invalid values."
        )

    result["temperature_anomaly_c"] = np.nan
    result["temperature_percentile"] = np.nan
    result["heat_signal"] = np.nan
    result["temperature_risk_category"] = "low"

    if (
        baseline_column is not None
        and baseline_column in result.columns
    ):

        baseline = pd.to_numeric(
            result[baseline_column],
            errors="coerce",
        )

        result["temperature_anomaly_c"] = (
            result["temperature_c"]
            - baseline
        )

    for index in result.index:

        anomaly = result.loc[
            index,
            "temperature_anomaly_c",
        ]

        if pd.isna(anomaly):
            anomaly_value = None
        else:
            anomaly_value = float(
                anomaly
            )

        result.loc[
            index,
            "heat_signal",
        ] = calculate_heat_signal(
            temperature_c=float(
                result.loc[
                    index,
                    "temperature_c",
                ]
            ),
            baseline_temperature_c=(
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
            temperature_percentile=None,
        )

        result.loc[
            index,
            "temperature_risk_category",
        ] = classify_temperature_risk(
            temperature_c=float(
                result.loc[
                    index,
                    "temperature_c",
                ]
            ),
            anomaly_c=anomaly_value,
        )

    return result


def add_temperature_context(
    events: pd.DataFrame,
    temperature_column: str = "temperature_c",
    baseline_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    Add temperature context to thermal events.

    This is a convenience wrapper around
    build_temperature_features().
    """

    return build_temperature_features(
        events,
        temperature_column=temperature_column,
        baseline_column=baseline_column,
    )


__all__ = [
    "validate_temperature",
    "calculate_temperature_anomaly",
    "calculate_temperature_percentile",
    "calculate_heat_signal",
    "classify_temperature_risk",
    "build_temperature_features",
    "add_temperature_context",
]