"""
Thermo-Guard
Group 2 - Context Intelligence
Flare Intelligence

Routine vs abnormal flare behavior.

This module uses historical temporal and intensity behavior
to create explainable routine-flare features.

It does NOT confirm a fire or industrial incident.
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


def _boolean(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    if column not in df.columns:
        return pd.Series(
            False,
            index=df.index,
            dtype=bool,
        )

    value = df[column]

    if value.dtype == bool:
        return value.fillna(False)

    return (
        value.astype(str)
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes",
                "y",
                "routine",
            ]
        )
    )


# ---------------------------------------------------------------------
# Historical activity
# ---------------------------------------------------------------------

def calculate_flare_activity_frequency(
    events: pd.DataFrame,
    flare_id_column: str = "flare_id",
    timestamp_column: str = "observation_time",
) -> pd.DataFrame:
    """
    Calculate historical observation frequency for each flare source.
    """

    result = events.copy()

    if flare_id_column not in result.columns:
        result["flare_observation_count"] = 0
        result["flare_activity_frequency"] = 0.0
        return result

    counts = (
        result.groupby(flare_id_column)[
            flare_id_column
        ]
        .transform("size")
    )

    result["flare_observation_count"] = (
        counts.fillna(0).astype(int)
    )

    if timestamp_column in result.columns:
        timestamps = pd.to_datetime(
            result[timestamp_column],
            errors="coerce",
        )

        result["_flare_timestamp"] = timestamps

        grouped = result.groupby(
            flare_id_column,
            dropna=False,
        )

        first_seen = grouped[
            "_flare_timestamp"
        ].transform("min")

        last_seen = grouped[
            "_flare_timestamp"
        ].transform("max")

        span_days = (
            (last_seen - first_seen)
            .dt.total_seconds()
            / 86400.0
        )

        span_days = span_days.clip(
            lower=1.0
        )

        result["flare_activity_frequency"] = (
            result["flare_observation_count"]
            / span_days
        )

        result = result.drop(
            columns=["_flare_timestamp"]
        )

    else:
        result["flare_activity_frequency"] = (
            result["flare_observation_count"]
            .astype(float)
        )

    return result


# ---------------------------------------------------------------------
# Intensity stability
# ---------------------------------------------------------------------

def calculate_flare_intensity_stability(
    events: pd.DataFrame,
    flare_id_column: str = "flare_id",
    frp_column: str = "frp",
) -> pd.DataFrame:
    """
    Calculate relative FRP stability for each flare source.

    Higher values indicate more stable historical intensity.
    """

    result = events.copy()

    if (
        flare_id_column not in result.columns
        or frp_column not in result.columns
    ):
        result["flare_intensity_stability"] = 0.0
        return result

    frp = pd.to_numeric(
        result[frp_column],
        errors="coerce",
    )

    temp = pd.DataFrame(
        {
            "flare_id": result[flare_id_column],
            "_frp": frp,
        },
        index=result.index,
    )

    grouped = temp.groupby(
        "flare_id",
        dropna=False,
    )["_frp"]

    mean_frp = grouped.transform("mean")
    std_frp = grouped.transform("std")

    coefficient_variation = (
        std_frp
        / mean_frp.replace(0, np.nan).abs()
    )

    stability = (
        1.0
        / (1.0 + coefficient_variation)
    )

    result["flare_intensity_stability"] = (
        stability
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


# ---------------------------------------------------------------------
# Temporal regularity
# ---------------------------------------------------------------------

def calculate_flare_temporal_regularity(
    events: pd.DataFrame,
    flare_id_column: str = "flare_id",
    timestamp_column: str = "observation_time",
) -> pd.DataFrame:
    """
    Estimate temporal regularity using observation intervals.

    Higher score = more regular observation timing.
    """

    result = events.copy()

    result["flare_temporal_regularity"] = 0.0

    if (
        flare_id_column not in result.columns
        or timestamp_column not in result.columns
    ):
        return result

    timestamps = pd.to_datetime(
        result[timestamp_column],
        errors="coerce",
    )

    temp = pd.DataFrame(
        {
            "flare_id": result[flare_id_column],
            "_time": timestamps,
        },
        index=result.index,
    )

    temp = temp.sort_values(
        ["flare_id", "_time"]
    )

    interval = (
        temp.groupby("flare_id")[
            "_time"
        ]
        .diff()
        .dt.total_seconds()
        / 86400.0
    )

    interval = interval.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    temp["_interval"] = interval

    grouped = temp.groupby(
        "flare_id",
        dropna=False,
    )["_interval"]

    mean_interval = grouped.transform("mean")
    std_interval = grouped.transform("std")

    cv = (
        std_interval
        / mean_interval.replace(0, np.nan).abs()
    )

    regularity = (
        1.0
        / (1.0 + cv)
    )

    temp["flare_temporal_regularity"] = (
        regularity
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    result.loc[
        temp.index,
        "flare_temporal_regularity",
    ] = temp[
        "flare_temporal_regularity"
    ]

    return result


# ---------------------------------------------------------------------
# Routine score
# ---------------------------------------------------------------------

def calculate_routine_flare_score(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine historical flare-behavior features into a routine score.
    """

    result = events.copy()

    intensity_stability = _numeric(
        result,
        "flare_intensity_stability",
    ).fillna(0.0)

    temporal_regularity = _numeric(
        result,
        "flare_temporal_regularity",
    ).fillna(0.0)

    frequency = _numeric(
        result,
        "flare_activity_frequency",
    ).fillna(0.0)

    # Saturating frequency contribution.
    frequency_score = (
        1.0 - np.exp(-frequency)
    ).clip(0.0, 1.0)

    result["routine_flare_score"] = (
        0.40 * intensity_stability
        + 0.35 * temporal_regularity
        + 0.25 * frequency_score
    ).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Routine classification
# ---------------------------------------------------------------------

def classify_routine_flare(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Classify flare behavior by routine score."""

    result = events.copy()

    score = _numeric(
        result,
        "routine_flare_score",
    )

    result["routine_flare_category"] = np.select(
        [
            score.isna(),
            score < 0.25,
            score < 0.50,
            score < 0.75,
            score >= 0.75,
        ],
        [
            "unknown",
            "abnormal_pattern",
            "weakly_routine",
            "moderately_routine",
            "strongly_routine",
        ],
        default="unknown",
    )

    result["is_routine_flare"] = (
        score >= 0.75
    ).fillna(False)

    return result


# ---------------------------------------------------------------------
# Complete builder
# ---------------------------------------------------------------------

def build_routine_flare_features(
    events: pd.DataFrame,
    flare_id_column: str = "flare_id",
    timestamp_column: str = "observation_time",
    frp_column: str = "frp",
) -> pd.DataFrame:
    """Build complete routine-flare features."""

    result = calculate_flare_activity_frequency(
        events,
        flare_id_column=flare_id_column,
        timestamp_column=timestamp_column,
    )

    result = calculate_flare_intensity_stability(
        result,
        flare_id_column=flare_id_column,
        frp_column=frp_column,
    )

    result = calculate_flare_temporal_regularity(
        result,
        flare_id_column=flare_id_column,
        timestamp_column=timestamp_column,
    )

    result = calculate_routine_flare_score(
        result
    )

    result = classify_routine_flare(
        result
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def routine_flare_summary(
    events: pd.DataFrame,
) -> dict:
    """Return routine-flare statistics."""

    score = _numeric(
        events,
        "routine_flare_score",
    )

    routine = _boolean(
        events,
        "is_routine_flare",
    )

    return {
        "event_count": int(len(events)),
        "routine_flare_records": int(routine.sum()),
        "non_routine_records": int((~routine).sum()),
        "mean_routine_score": (
            float(score.mean())
            if score.notna().any()
            else np.nan
        ),
        "score_range": (
            float(score.min())
            if score.notna().any()
            else np.nan,
            float(score.max())
            if score.notna().any()
            else np.nan,
        ),
        "categories": (
            events[
                "routine_flare_category"
            ]
            .value_counts()
            .to_dict()
            if "routine_flare_category"
            in events.columns
            else {}
        ),
    }