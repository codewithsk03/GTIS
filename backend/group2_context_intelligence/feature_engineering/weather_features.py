"""
Weather feature engineering for Group 2 Context Intelligence.

Converts temperature, humidity, precipitation and wind context
into normalized event-level features for downstream classification
and fire-risk assessment.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _first_existing(
    df: pd.DataFrame,
    candidates: Iterable[str],
    default=np.nan,
) -> pd.Series:
    """Return the first available column from candidates."""
    for column in candidates:
        if column in df.columns:
            return df[column]
    return pd.Series(default, index=df.index)


def _numeric(
    series: pd.Series,
    default: float = np.nan,
) -> pd.Series:
    """Safely convert values to numeric."""
    result = pd.to_numeric(series, errors="coerce")
    if pd.isna(default):
        return result
    return result.fillna(default)


def _normalize_0_1(series: pd.Series) -> pd.Series:
    """Clip a numeric series to [0, 1]."""
    return pd.to_numeric(series, errors="coerce").clip(0.0, 1.0)


def build_weather_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build event-level weather features.

    Supported inputs include:
        event_id
        temperature / temperature_c
        humidity / relative_humidity
        precipitation / precipitation_mm
        wind_speed / wind_speed_ms
        wind_direction / wind_direction_deg
        fire_weather_score

    The function tolerates missing optional columns.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    result = df.copy()

    # ------------------------------------------------------------------
    # Temperature
    # ------------------------------------------------------------------

    temperature = _first_existing(
        result,
        [
            "temperature_c",
            "temperature",
            "temp_c",
            "temperature_2m",
            "t2m",
        ],
    )

    result["temperature_c"] = _numeric(temperature)

    # High-temperature signal.
    # This is a contextual feature, not a fire detector.
    result["high_temperature_signal"] = (
        (result["temperature_c"] - 25.0) / 20.0
    ).clip(0.0, 1.0)

    # ------------------------------------------------------------------
    # Humidity
    # ------------------------------------------------------------------

    humidity = _first_existing(
        result,
        [
            "relative_humidity",
            "humidity",
            "humidity_pct",
            "relative_humidity_pct",
        ],
    )

    humidity = _numeric(humidity)

    # Accept both 0–1 and 0–100 formats.
    humidity_max = humidity.max(skipna=True)

    if pd.notna(humidity_max) and humidity_max <= 1.0:
        humidity = humidity * 100.0

    result["relative_humidity_pct"] = humidity.clip(0.0, 100.0)

    # Low humidity increases dryness context.
    result["low_humidity_signal"] = (
        (40.0 - result["relative_humidity_pct"]) / 40.0
    ).clip(0.0, 1.0)

    # ------------------------------------------------------------------
    # Precipitation
    # ------------------------------------------------------------------

    precipitation = _first_existing(
        result,
        [
            "precipitation_mm",
            "precipitation",
            "rainfall_mm",
            "rain_mm",
            "total_precipitation",
        ],
    )

    result["precipitation_mm"] = _numeric(
        precipitation,
        default=0.0,
    ).clip(lower=0.0)

    result["dryness_precipitation_signal"] = (
        1.0 / (1.0 + result["precipitation_mm"])
    ).clip(0.0, 1.0)

    # ------------------------------------------------------------------
    # Wind
    # ------------------------------------------------------------------

    wind_speed = _first_existing(
        result,
        [
            "wind_speed_ms",
            "wind_speed",
            "wind_10m",
            "wind_speed_10m",
        ],
    )

    result["wind_speed_ms"] = _numeric(wind_speed)

    # Wind contribution saturates around 15 m/s.
    result["wind_strength_signal"] = (
        result["wind_speed_ms"] / 15.0
    ).clip(0.0, 1.0)

    wind_direction = _first_existing(
        result,
        [
            "wind_direction_deg",
            "wind_direction",
            "wind_dir",
        ],
    )

    result["wind_direction_deg"] = (
        _numeric(wind_direction) % 360
    )

    result["wind_direction_available"] = (
        result["wind_direction_deg"].notna()
    )

    # ------------------------------------------------------------------
    # Existing fire-weather score
    # ------------------------------------------------------------------

    fire_weather = _first_existing(
        result,
        [
            "fire_weather_score",
            "weather_fire_score",
            "fire_risk_weather_score",
        ],
    )

    result["fire_weather_score"] = _numeric(fire_weather)

    # Handle either 0–1 or 0–100 scoring.
    fw_max = result["fire_weather_score"].max(skipna=True)

    if pd.notna(fw_max) and fw_max > 1.0:
        result["fire_weather_score"] = (
            result["fire_weather_score"] / 100.0
        )

    result["fire_weather_score"] = _normalize_0_1(
        result["fire_weather_score"]
    )

    result["fire_weather_score_available"] = (
        result["fire_weather_score"].notna()
    )

    # ------------------------------------------------------------------
    # Derived weather stress signals
    # ------------------------------------------------------------------

    result["weather_dryness_signal"] = (
        0.60 * result["low_humidity_signal"].fillna(0.0)
        + 0.40 * result["dryness_precipitation_signal"].fillna(0.0)
    ).clip(0.0, 1.0)

    result["thermal_weather_stress"] = (
        0.40 * result["high_temperature_signal"].fillna(0.0)
        + 0.35 * result["weather_dryness_signal"].fillna(0.0)
        + 0.25 * result["wind_strength_signal"].fillna(0.0)
    ).clip(0.0, 1.0)

    # ------------------------------------------------------------------
    # Fire-weather context score
    # ------------------------------------------------------------------

    calculated_weather_score = (
        0.35 * result["high_temperature_signal"].fillna(0.0)
        + 0.30 * result["weather_dryness_signal"].fillna(0.0)
        + 0.20 * result["wind_strength_signal"].fillna(0.0)
        + 0.15 * result["dryness_precipitation_signal"].fillna(0.0)
    ).clip(0.0, 1.0)

    result["calculated_fire_weather_score"] = (
        calculated_weather_score
    )

    # Prefer externally calculated fire-weather score when available.
    result["effective_fire_weather_score"] = (
        result["fire_weather_score"]
        .fillna(result["calculated_fire_weather_score"])
        .clip(0.0, 1.0)
    )

    # ------------------------------------------------------------------
    # Weather context classification
    # ------------------------------------------------------------------

    result["weather_context_class"] = np.select(
        [
            result["effective_fire_weather_score"] >= 0.75,
            result["effective_fire_weather_score"] >= 0.50,
            result["effective_fire_weather_score"] >= 0.25,
        ],
        [
            "high_fire_weather",
            "moderate_fire_weather",
            "low_fire_weather",
        ],
        default="minimal_fire_weather",
    )

    # ------------------------------------------------------------------
    # Weather availability
    # ------------------------------------------------------------------

    result["weather_data_available"] = (
        result["temperature_c"].notna()
        | result["relative_humidity_pct"].notna()
        | result["precipitation_mm"].notna()
        | result["wind_speed_ms"].notna()
        | result["fire_weather_score_available"]
    )

    # ------------------------------------------------------------------
    # Stable Group 3 feature set
    # ------------------------------------------------------------------

    feature_columns = [
        "event_id",
        "temperature_c",
        "high_temperature_signal",
        "relative_humidity_pct",
        "low_humidity_signal",
        "precipitation_mm",
        "dryness_precipitation_signal",
        "wind_speed_ms",
        "wind_strength_signal",
        "wind_direction_deg",
        "wind_direction_available",
        "fire_weather_score",
        "fire_weather_score_available",
        "weather_dryness_signal",
        "thermal_weather_stress",
        "calculated_fire_weather_score",
        "effective_fire_weather_score",
        "weather_context_class",
        "weather_data_available",
    ]

    feature_columns = [
        column
        for column in feature_columns
        if column in result.columns
    ]

    return result[feature_columns].copy()


def build_weather_feature_summary(
    df: pd.DataFrame,
) -> dict:
    """Return a compact validation summary."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    return {
        "rows": int(len(df)),
        "unique_events": (
            int(df["event_id"].nunique())
            if "event_id" in df.columns
            else None
        ),
        "weather_data_available": (
            int(df["weather_data_available"].sum())
            if "weather_data_available" in df.columns
            else None
        ),
        "mean_effective_fire_weather_score": (
            float(
                df["effective_fire_weather_score"].mean()
            )
            if "effective_fire_weather_score" in df.columns
            else None
        ),
        "high_fire_weather_events": (
            int(
                (
                    df["weather_context_class"]
                    == "high_fire_weather"
                ).sum()
            )
            if "weather_context_class" in df.columns
            else None
        ),
    }


__all__ = [
    "build_weather_features",
    "build_weather_feature_summary",
]