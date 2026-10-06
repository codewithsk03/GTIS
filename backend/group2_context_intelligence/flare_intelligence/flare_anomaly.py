"""
Thermo-Guard
Group 2 - Context Intelligence
Flare Intelligence

Known-flare anomaly detection.

This module identifies deviations from expected flare behavior
using explainable statistical features.

It does NOT confirm an industrial fire.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _numeric(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    if column not in df.columns:
        return pd.Series(
            np.nan,
            index=df.index,
            dtype="float64",
        )

    return pd.to_numeric(
        df[column],
        errors="coerce",
    )


# ---------------------------------------------------------------------
# Intensity deviation
# ---------------------------------------------------------------------

def calculate_flare_intensity_deviation(
    events: pd.DataFrame,
    frp_column: str = "frp",
    flare_id_column: str = "flare_id",
) -> pd.DataFrame:
    """
    Calculate robust FRP deviation from each flare's historical median.
    """

    result = events.copy()

    if (
        frp_column not in result.columns
        or flare_id_column not in result.columns
    ):
        result["flare_intensity_deviation"] = 0.0
        result["flare_intensity_anomaly"] = 0.0
        return result

    frp = _numeric(
        result,
        frp_column,
    )

    temp = pd.DataFrame(
        {
            "flare_id": result[flare_id_column],
            "_frp": frp,
        },
        index=result.index,
    )

    median = temp.groupby(
        "flare_id",
        dropna=False,
    )["_frp"].transform("median")

    mad = temp.groupby(
        "flare_id",
        dropna=False,
    )["_frp"].transform(
        lambda x: np.median(
            np.abs(
                x.dropna()
                - np.median(x.dropna())
            )
        )
        if x.notna().any()
        else np.nan
    )

    robust_scale = (
        1.4826 * mad
    ).replace(0, np.nan)

    deviation = (
        (frp - median).abs()
        / robust_scale
    )

    result["flare_intensity_deviation"] = (
        deviation
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    result["flare_intensity_anomaly"] = (
        1.0
        - np.exp(
            -result[
                "flare_intensity_deviation"
            ] / 3.0
        )
    ).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Persistence deviation
# ---------------------------------------------------------------------

def calculate_flare_activity_anomaly(
    events: pd.DataFrame,
    frequency_column: str = "flare_activity_frequency",
) -> pd.DataFrame:
    """
    Detect unusually high or low flare activity frequency.
    """

    result = events.copy()

    frequency = _numeric(
        result,
        frequency_column,
    )

    if frequency.notna().sum() < 2:
        result["flare_activity_anomaly"] = 0.0
        return result

    median = frequency.median()

    mad = np.median(
        np.abs(
            frequency.dropna()
            - median
        )
    )

    scale = (
        1.4826 * mad
    )

    if scale <= 0:
        scale = max(
            float(frequency.std()),
            1.0,
        )

    robust_z = (
        (frequency - median).abs()
        / scale
    )

    result["flare_activity_anomaly"] = (
        1.0
        - np.exp(
            -robust_z / 3.0
        )
    ).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Routine contradiction
# ---------------------------------------------------------------------

def calculate_routine_contradiction(
    events: pd.DataFrame,
    routine_score_column: str = "routine_flare_score",
) -> pd.DataFrame:
    """
    Convert low routine consistency into anomaly evidence.
    """

    result = events.copy()

    score = _numeric(
        result,
        routine_score_column,
    ).fillna(0.0)

    result["routine_contradiction_score"] = (
        1.0 - score
    ).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Distance anomaly
# ---------------------------------------------------------------------

def calculate_flare_distance_anomaly(
    events: pd.DataFrame,
    distance_column: str = "flare_distance_km",
) -> pd.DataFrame:
    """
    Create anomaly evidence when a thermal event is far from
    the associated known flare source.
    """

    result = events.copy()

    distance = _numeric(
        result,
        distance_column,
    )

    result["flare_distance_anomaly"] = np.select(
        [
            distance.isna(),
            distance <= 1,
            distance <= 5,
            distance <= 10,
            distance <= 25,
            distance > 25,
        ],
        [
            0.0,
            0.0,
            0.10,
            0.25,
            0.60,
            1.00,
        ],
        default=0.0,
    )

    return result


# ---------------------------------------------------------------------
# Combined anomaly score
# ---------------------------------------------------------------------

def calculate_flare_anomaly_score(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine flare anomaly evidence.

    Higher score = more unusual relative to known flare context.
    """

    result = events.copy()

    intensity = _numeric(
        result,
        "flare_intensity_anomaly",
    ).fillna(0.0)

    activity = _numeric(
        result,
        "flare_activity_anomaly",
    ).fillna(0.0)

    routine = _numeric(
        result,
        "routine_contradiction_score",
    ).fillna(0.0)

    distance = _numeric(
        result,
        "flare_distance_anomaly",
    ).fillna(0.0)

    result["flare_anomaly_score"] = (
        0.35 * intensity
        + 0.25 * activity
        + 0.25 * routine
        + 0.15 * distance
    ).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Anomaly classification
# ---------------------------------------------------------------------

def classify_flare_anomaly(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Categorize flare anomaly score."""

    result = events.copy()

    score = _numeric(
        result,
        "flare_anomaly_score",
    )

    result["flare_anomaly_category"] = np.select(
        [
            score.isna(),
            score < 0.25,
            score < 0.50,
            score < 0.75,
            score >= 0.75,
        ],
        [
            "unknown",
            "normal",
            "low_anomaly",
            "moderate_anomaly",
            "high_anomaly",
        ],
        default="unknown",
    )

    result["is_anomalous_flare"] = (
        score >= 0.75
    ).fillna(False)

    return result


# ---------------------------------------------------------------------
# Complete builder
# ---------------------------------------------------------------------

def build_flare_anomaly_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Build complete flare anomaly features."""

    result = calculate_flare_intensity_deviation(
        events
    )

    result = calculate_flare_activity_anomaly(
        result
    )

    result = calculate_routine_contradiction(
        result
    )

    result = calculate_flare_distance_anomaly(
        result
    )

    result = calculate_flare_anomaly_score(
        result
    )

    result = classify_flare_anomaly(
        result
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def flare_anomaly_summary(
    events: pd.DataFrame,
) -> dict:
    """Return flare anomaly statistics."""

    score = _numeric(
        events,
        "flare_anomaly_score",
    )

    anomalous = (
        events["is_anomalous_flare"]
        if "is_anomalous_flare" in events.columns
        else pd.Series(False, index=events.index)
    )

    return {
        "event_count": int(len(events)),
        "anomalous_flare_records": int(
            anomalous.fillna(False).sum()
        ),
        "mean_anomaly_score": (
            float(score.mean())
            if score.notna().any()
            else np.nan
        ),
        "max_anomaly_score": (
            float(score.max())
            if score.notna().any()
            else np.nan
        ),
        "categories": (
            events[
                "flare_anomaly_category"
            ]
            .value_counts()
            .to_dict()
            if "flare_anomaly_category"
            in events.columns
            else {}
        ),
    }