"""
Precipitation context utilities for Group 2.

Calculates precipitation-derived environmental features for
thermal events:
- precipitation validation
- rainfall anomaly
- recent rainfall signal
- dryness suppression signal
- precipitation risk category
- event-level precipitation features
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def validate_precipitation(
    precipitation_mm: float,
) -> float:
    """Validate precipitation in millimetres."""

    value = float(precipitation_mm)

    if not np.isfinite(value):
        raise ValueError(
            "precipitation_mm must be finite."
        )

    if value < 0:
        raise ValueError(
            "precipitation_mm cannot be negative."
        )

    return value


def calculate_precipitation_anomaly(
    precipitation_mm: float,
    baseline_precipitation_mm: float,
) -> float:
    """
    Calculate precipitation anomaly relative to baseline.

    Negative values indicate less rainfall than normal.
    """

    precipitation = validate_precipitation(
        precipitation_mm
    )

    baseline = validate_precipitation(
        baseline_precipitation_mm
    )

    return float(
        precipitation - baseline
    )


def calculate_rainfall_signal(
    precipitation_mm: float,
    dry_threshold_mm: float = 1.0,
    wet_threshold_mm: float = 10.0,
) -> float:
    """
    Calculate normalized rainfall signal.

    0 = little/no rainfall
    1 = substantial rainfall
    """

    precipitation = validate_precipitation(
        precipitation_mm
    )

    if dry_threshold_mm < 0:
        raise ValueError(
            "dry_threshold_mm cannot be negative."
        )

    if wet_threshold_mm <= dry_threshold_mm:
        raise ValueError(
            "wet_threshold_mm must be greater than "
            "dry_threshold_mm."
        )

    signal = (
        precipitation - dry_threshold_mm
    ) / (
        wet_threshold_mm - dry_threshold_mm
    )

    return float(
        np.clip(
            signal,
            0.0,
            1.0,
        )
    )


def calculate_rainfall_deficit_signal(
    precipitation_mm: float,
    baseline_precipitation_mm: Optional[float] = None,
) -> float:
    """
    Calculate a normalized rainfall-deficit / dryness signal.

    Higher values indicate weaker rainfall conditions.
    """

    precipitation = validate_precipitation(
        precipitation_mm
    )

    # 0 mm rainfall -> maximum deficit signal.
    # 10+ mm rainfall -> minimum deficit signal.
    absolute_dryness = 1.0 - calculate_rainfall_signal(
        precipitation,
        dry_threshold_mm=0.0,
        wet_threshold_mm=10.0,
    )

    signals = [
        absolute_dryness
    ]

    if baseline_precipitation_mm is not None:

        baseline = validate_precipitation(
            baseline_precipitation_mm
        )

        if baseline == 0:
            anomaly_signal = (
                1.0
                if precipitation == 0
                else 0.0
            )
        else:

            deficit_ratio = (
                baseline - precipitation
            ) / baseline

            anomaly_signal = np.clip(
                deficit_ratio,
                0.0,
                1.0,
            )

        signals.append(
            float(anomaly_signal)
        )

    return float(
        np.mean(signals)
    )


def calculate_precipitation_percentile(
    precipitation_mm: float,
    historical_precipitation: pd.Series,
) -> float:
    """Calculate empirical precipitation percentile."""

    precipitation = validate_precipitation(
        precipitation_mm
    )

    history = pd.to_numeric(
        historical_precipitation,
        errors="coerce",
    ).dropna()

    if history.empty:
        return np.nan

    values = history.to_numpy(
        dtype=float
    )

    values = values[
        np.isfinite(values)
        & (values >= 0)
    ]

    if len(values) == 0:
        return np.nan

    percentile = (
        np.sum(
            values <= precipitation
        )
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


def classify_precipitation_risk(
    precipitation_mm: float,
    anomaly_mm: Optional[float] = None,
) -> str:
    """
    Classify rainfall-related dryness risk.

    Categories:
        low
        moderate
        high
        extreme
    """

    precipitation = validate_precipitation(
        precipitation_mm
    )

    score = 0.0

    # Low rainfall means stronger persistence/dryness
    # conditions for fire-weather interpretation.
    if precipitation <= 0.1:
        score += 3.0
    elif precipitation <= 1.0:
        score += 2.0
    elif precipitation <= 5.0:
        score += 1.0

    if anomaly_mm is not None:

        anomaly = float(
            anomaly_mm
        )

        # Negative anomaly = less rainfall than baseline.
        if anomaly <= -10:
            score += 3.0
        elif anomaly <= -5:
            score += 2.0
        elif anomaly < 0:
            score += 1.0

    if score >= 5:
        return "extreme"

    if score >= 3:
        return "high"

    if score >= 1:
        return "moderate"

    return "low"


def calculate_recent_rainfall(
    rainfall_series: pd.Series,
) -> float:
    """
    Calculate total recent rainfall.

    The supplied series should represent rainfall observations
    over the desired recent window, such as 24h, 48h, or 7d.
    """

    values = pd.to_numeric(
        rainfall_series,
        errors="coerce",
    ).dropna()

    if values.empty:
        return 0.0

    values = values[
        np.isfinite(values)
        & (values >= 0)
    ]

    return float(
        values.sum()
    )


def calculate_recent_rainfall_signal(
    rainfall_series: pd.Series,
    wet_threshold_mm: float = 10.0,
) -> float:
    """
    Calculate normalized recent-rainfall signal.

    0 = no meaningful recent rainfall
    1 = rainfall at or above threshold
    """

    total_rainfall = calculate_recent_rainfall(
        rainfall_series
    )

    if wet_threshold_mm <= 0:
        raise ValueError(
            "wet_threshold_mm must be greater than 0."
        )

    return float(
        np.clip(
            total_rainfall / wet_threshold_mm,
            0.0,
            1.0,
        )
    )


def build_precipitation_features(
    data: pd.DataFrame,
    precipitation_column: str = "precipitation_mm",
    baseline_column: Optional[str] = (
        "baseline_precipitation_mm"
    ),
) -> pd.DataFrame:
    """Build precipitation-derived event features."""

    if not isinstance(
        data,
        pd.DataFrame,
    ):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    if precipitation_column not in data.columns:
        raise ValueError(
            f"Missing column: {precipitation_column}"
        )

    result = data.copy()

    result["precipitation_mm"] = pd.to_numeric(
        result[precipitation_column],
        errors="coerce",
    )

    if result["precipitation_mm"].isna().any():
        raise ValueError(
            "precipitation data contains invalid values."
        )

    if (
        result["precipitation_mm"] < 0
    ).any():
        raise ValueError(
            "precipitation cannot be negative."
        )

    result["precipitation_anomaly_mm"] = np.nan
    result["rainfall_signal"] = np.nan
    result["rainfall_deficit_signal"] = np.nan
    result["precipitation_risk_category"] = "low"

    if (
        baseline_column is not None
        and baseline_column in result.columns
    ):

        baseline = pd.to_numeric(
            result[baseline_column],
            errors="coerce",
        )

        if (baseline < 0).any():
            raise ValueError(
                "baseline precipitation cannot be negative."
            )

        result["precipitation_anomaly_mm"] = (
            result["precipitation_mm"]
            - baseline
        )

    for index in result.index:

        anomaly = result.loc[
            index,
            "precipitation_anomaly_mm",
        ]

        anomaly_value = (
            None
            if pd.isna(anomaly)
            else float(anomaly)
        )

        precipitation = float(
            result.loc[
                index,
                "precipitation_mm",
            ]
        )

        baseline_value = None

        if (
            baseline_column is not None
            and baseline_column in result.columns
            and pd.notna(
                result.loc[
                    index,
                    baseline_column,
                ]
            )
        ):
            baseline_value = float(
                result.loc[
                    index,
                    baseline_column,
                ]
            )

        result.loc[
            index,
            "rainfall_signal",
        ] = calculate_rainfall_signal(
            precipitation
        )

        result.loc[
            index,
            "rainfall_deficit_signal",
        ] = calculate_rainfall_deficit_signal(
            precipitation_mm=precipitation,
            baseline_precipitation_mm=baseline_value,
        )

        result.loc[
            index,
            "precipitation_risk_category",
        ] = classify_precipitation_risk(
            precipitation_mm=precipitation,
            anomaly_mm=anomaly_value,
        )

    return result


def add_precipitation_context(
    events: pd.DataFrame,
    precipitation_column: str = "precipitation_mm",
    baseline_column: Optional[str] = None,
) -> pd.DataFrame:
    """Convenience wrapper for precipitation features."""

    return build_precipitation_features(
        events,
        precipitation_column=precipitation_column,
        baseline_column=baseline_column,
    )


__all__ = [
    "validate_precipitation",
    "calculate_precipitation_anomaly",
    "calculate_rainfall_signal",
    "calculate_rainfall_deficit_signal",
    "calculate_precipitation_percentile",
    "classify_precipitation_risk",
    "calculate_recent_rainfall",
    "calculate_recent_rainfall_signal",
    "build_precipitation_features",
    "add_precipitation_context",
]