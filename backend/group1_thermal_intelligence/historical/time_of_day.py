"""
Time-of-day and temporal activity features for THERMO-GUARD.

This module derives event-level temporal characteristics from the
event timestamp.

It does not recompute FIRMS observations or historical FRP statistics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_EVENT_COLUMNS = {
    "event_id",
}


OUTPUT_COLUMNS = [
    "event_id",
    "event_timestamp",
    "event_hour",
    "event_minute",
    "event_weekday",
    "event_month",
    "event_quarter",
    "event_day_of_year",
    "time_of_day_period",
    "is_weekend",
    "day_night",
]


def _resolve_timestamp_column(
    events: pd.DataFrame,
) -> str:
    """
    Resolve the best available event timestamp column.

    Preferred order:
        event_start_time
        start_time
        event_time
        first_observation_time
        timestamp
    """

    candidates = [
        "event_start_time",
        "start_time",
        "event_time",
        "first_observation_time",
        "timestamp",
    ]

    for column in candidates:
        if column in events.columns:
            return column

    raise ValueError(
        "No event timestamp column found. "
        f"Expected one of: {candidates}"
    )


def validate_time_of_day_input(
    events: pd.DataFrame,
) -> None:
    """
    Validate event dataframe.
    """

    if not isinstance(
        events,
        pd.DataFrame,
    ):
        raise TypeError(
            "events must be a pandas DataFrame."
        )

    missing = (
        REQUIRED_EVENT_COLUMNS
        - set(events.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if events.empty:
        raise ValueError(
            "events dataframe is empty."
        )

    if events["event_id"].isna().any():
        raise ValueError(
            "event_id contains missing values."
        )

    timestamp_column = _resolve_timestamp_column(
        events
    )

    timestamps = pd.to_datetime(
        events[timestamp_column],
        errors="coerce",
    )

    if timestamps.isna().any():
        raise ValueError(
            f"{timestamp_column} contains invalid timestamps."
        )


def classify_time_of_day(
    hour: pd.Series,
) -> pd.Series:
    """
    Classify event hour into broad time-of-day periods.

    00-05   night
    06-11   morning
    12-16   afternoon
    17-20   evening
    21-23   night
    """

    values = pd.to_numeric(
        hour,
        errors="coerce",
    )

    result = pd.Series(
        "unknown",
        index=values.index,
        dtype="object",
    )

    result.loc[
        values.notna()
        & (
            (values < 6)
            | (values >= 21)
        )
    ] = "night"

    result.loc[
        values.notna()
        & (values >= 6)
        & (values < 12)
    ] = "morning"

    result.loc[
        values.notna()
        & (values >= 12)
        & (values < 17)
    ] = "afternoon"

    result.loc[
        values.notna()
        & (values >= 17)
        & (values < 21)
    ] = "evening"

    return result


def derive_day_night(
    events: pd.DataFrame,
    timestamps: pd.Series,
) -> pd.Series:
    """
    Use an existing FIRMS day/night field when available.

    Otherwise derive a simple clock-based category.

    The derived value is explicitly marked as estimated.
    """

    candidate_columns = [
        "day_night",
        "daynight",
        "day_night_flag",
    ]

    for column in candidate_columns:
        if column in events.columns:
            values = (
                events[column]
                .astype("string")
                .str.upper()
                .str.strip()
            )

            result = pd.Series(
                "unknown",
                index=events.index,
                dtype="object",
            )

            result.loc[
                values.isin(
                    ["D", "DAY", "1"]
                )
            ] = "day"

            result.loc[
                values.isin(
                    ["N", "NIGHT", "0"]
                )
            ] = "night"

            return result

    hours = timestamps.dt.hour

    result = pd.Series(
        "estimated",
        index=events.index,
        dtype="object",
    )

    result.loc[
        (hours >= 6)
        & (hours < 18)
    ] = "day_estimated"

    result.loc[
        (hours < 6)
        | (hours >= 18)
    ] = "night_estimated"

    return result


def build_time_of_day_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build event-level time-of-day features.
    """

    validate_time_of_day_input(
        events
    )

    timestamp_column = (
        _resolve_timestamp_column(events)
    )

    timestamps = pd.to_datetime(
        events[timestamp_column],
        errors="coerce",
    )

    output = pd.DataFrame(
        index=events.index
    )

    output["event_id"] = (
        events["event_id"].values
    )

    output["event_timestamp"] = (
        timestamps.values
    )

    output["event_hour"] = (
        timestamps.dt.hour.values
    )

    output["event_minute"] = (
        timestamps.dt.minute.values
    )

    output["event_weekday"] = (
        timestamps.dt.dayofweek.values
    )

    output["event_month"] = (
        timestamps.dt.month.values
    )

    output["event_quarter"] = (
        timestamps.dt.quarter.values
    )

    output["event_day_of_year"] = (
        timestamps.dt.dayofyear.values
    )

    output["time_of_day_period"] = (
        classify_time_of_day(
            timestamps.dt.hour
        ).values
    )

    output["is_weekend"] = (
        timestamps.dt.dayofweek >= 5
    ).values

    output["day_night"] = (
        derive_day_night(
            events,
            timestamps,
        ).values
    )

    return output[
        OUTPUT_COLUMNS
    ].reset_index(
        drop=True
    )


def build_temporal_activity_summary(
    time_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build overall temporal activity distribution.

    This is a compact summary and does not alter event-level output.
    """

    if not isinstance(
        time_features,
        pd.DataFrame,
    ):
        raise TypeError(
            "time_features must be a pandas DataFrame."
        )

    if time_features.empty:
        raise ValueError(
            "time_features is empty."
        )

    required = {
        "event_id",
        "event_hour",
        "event_month",
        "time_of_day_period",
        "day_night",
    }

    missing = (
        required
        - set(time_features.columns)
    )

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    total = len(time_features)

    period_counts = (
        time_features[
            "time_of_day_period"
        ]
        .value_counts()
    )

    rows = []

    for period, count in period_counts.items():
        rows.append(
            {
                "dimension": "time_of_day_period",
                "category": period,
                "event_count": int(count),
                "event_ratio": float(
                    count / total
                ),
            }
        )

    day_night_counts = (
        time_features[
            "day_night"
        ]
        .value_counts()
    )

    for category, count in day_night_counts.items():
        rows.append(
            {
                "dimension": "day_night",
                "category": category,
                "event_count": int(count),
                "event_ratio": float(
                    count / total
                ),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "dimension",
            "category",
            "event_count",
            "event_ratio",
        ],
    )


def validate_time_of_day_output(
    output: pd.DataFrame,
) -> None:
    """
    Validate time-of-day feature output.
    """

    if not isinstance(
        output,
        pd.DataFrame,
    ):
        raise TypeError(
            "output must be a pandas DataFrame."
        )

    missing = (
        set(OUTPUT_COLUMNS)
        - set(output.columns)
    )

    if missing:
        raise ValueError(
            f"Missing output columns: {sorted(missing)}"
        )

    if output.empty:
        raise ValueError(
            "Time-of-day output is empty."
        )

    if output["event_id"].isna().any():
        raise ValueError(
            "event_id contains missing values."
        )

    hours = pd.to_numeric(
        output["event_hour"],
        errors="coerce",
    )

    if hours.isna().any():
        raise ValueError(
            "event_hour contains invalid values."
        )

    if ((hours < 0) | (hours > 23)).any():
        raise ValueError(
            "event_hour must be between 0 and 23."
        )

    minutes = pd.to_numeric(
        output["event_minute"],
        errors="coerce",
    )

    if minutes.isna().any():
        raise ValueError(
            "event_minute contains invalid values."
        )

    if ((minutes < 0) | (minutes > 59)).any():
        raise ValueError(
            "event_minute must be between 0 and 59."
        )

    valid_periods = {
        "night",
        "morning",
        "afternoon",
        "evening",
        "unknown",
    }

    periods = set(
        output[
            "time_of_day_period"
        ]
        .dropna()
        .unique()
    )

    invalid_periods = (
        periods - valid_periods
    )

    if invalid_periods:
        raise ValueError(
            f"Invalid time-of-day periods: "
            f"{invalid_periods}"
        )

    if output["is_weekend"].isna().any():
        raise ValueError(
            "is_weekend contains missing values."
        )

    print(
        "Time-of-day validation: PASS"
    )