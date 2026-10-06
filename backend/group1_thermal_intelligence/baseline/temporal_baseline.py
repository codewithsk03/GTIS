from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "event_id",
    "start_time",
]

OUTPUT_COLUMNS = [
    "event_id",
    "event_timestamp",
    "event_hour",
    "event_weekday",
    "historical_temporal_count",
    "historical_temporal_mean",
    "historical_temporal_median",
    "historical_temporal_std",
    "historical_temporal_min",
    "historical_temporal_max",
    "historical_temporal_p25",
    "historical_temporal_p75",
    "historical_temporal_p90",
    "historical_temporal_p95",
    "temporal_activity_ratio",
    "temporal_baseline_available",
]


def validate_temporal_baseline_input(
    events: pd.DataFrame,
) -> None:

    if not isinstance(events, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    missing = [
        c
        for c in REQUIRED_COLUMNS
        if c not in events.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if events.empty:
        raise ValueError(
            "Input DataFrame is empty."
        )

    if events["event_id"].isna().any():
        raise ValueError(
            "event_id contains missing values."
        )

    if events["event_id"].duplicated().any():
        raise ValueError(
            "event_id must be unique."
        )

    timestamps = pd.to_datetime(
        events["start_time"],
        errors="coerce",
    )

    if timestamps.isna().all():
        raise ValueError(
            "start_time contains no valid timestamps."
        )


def build_temporal_baseline(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Memory-efficient temporal baseline.

    Temporal bucket:
        weekday + hour = 168 possible buckets

    For every event, only strictly earlier events are used.

    No large (n x 168) matrix is created.
    """

    validate_temporal_baseline_input(events)

    df = events[
        [
            "event_id",
            "start_time",
        ]
    ].copy()

    df["event_timestamp"] = pd.to_datetime(
        df["start_time"],
        errors="coerce",
    )

    df = df.sort_values(
        [
            "event_timestamp",
            "event_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    ts = df["event_timestamp"]

    df["event_hour"] = (
        ts.dt.hour.astype(np.int8)
    )

    df["event_weekday"] = (
        ts.dt.weekday.astype(np.int8)
    )

    n = len(df)

    hours = df[
        "event_hour"
    ].to_numpy()

    weekdays = df[
        "event_weekday"
    ].to_numpy()

    bucket_codes = (
        weekdays * 24 + hours
    ).astype(np.int16)

    # ---------------------------------------------------------
    # STRICTLY-BEFORE TEMPORAL COUNT
    # ---------------------------------------------------------

    historical_temporal_count = np.empty(
        n,
        dtype=np.int64,
    )

    bucket_counts = np.zeros(
        168,
        dtype=np.int64,
    )

    for i in range(n):

        bucket = bucket_codes[i]

        # Count BEFORE current event.
        historical_temporal_count[i] = (
            bucket_counts[bucket]
        )

        # Add current event after feature calculation.
        bucket_counts[bucket] += 1

    # ---------------------------------------------------------
    # HISTORICAL TEMPORAL DISTRIBUTION
    #
    # Instead of constructing an n x 168 matrix,
    # calculate statistics from only the 168 bucket counts
    # at each temporal state.
    # ---------------------------------------------------------

    historical_temporal_mean = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_temporal_median = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_temporal_std = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_temporal_min = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_temporal_max = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_temporal_p25 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_temporal_p75 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_temporal_p90 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_temporal_p95 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    temporal_activity_ratio = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    temporal_baseline_available = np.zeros(
        n,
        dtype=bool,
    )

    bucket_counts = np.zeros(
        168,
        dtype=np.int64,
    )

    historical_event_count = 0

    # ---------------------------------------------------------
    # Process event stream.
    # ---------------------------------------------------------

    for i in range(n):

        bucket = bucket_codes[i]

        if historical_event_count > 0:

            counts = bucket_counts.astype(
                np.float64,
                copy=False,
            )

            historical_temporal_mean[i] = (
                counts.mean()
            )

            historical_temporal_median[i] = (
                np.median(counts)
            )

            historical_temporal_std[i] = (
                counts.std()
            )

            historical_temporal_min[i] = (
                counts.min()
            )

            historical_temporal_max[i] = (
                counts.max()
            )

            historical_temporal_p25[i] = (
                np.percentile(
                    counts,
                    25,
                )
            )

            historical_temporal_p75[i] = (
                np.percentile(
                    counts,
                    75,
                )
            )

            historical_temporal_p90[i] = (
                np.percentile(
                    counts,
                    90,
                )
            )

            historical_temporal_p95[i] = (
                np.percentile(
                    counts,
                    95,
                )
            )

            if (
                historical_temporal_mean[i]
                > 0
            ):
                temporal_activity_ratio[i] = (
                    historical_temporal_count[i]
                    / historical_temporal_mean[i]
                )

            temporal_baseline_available[i] = True

        bucket_counts[bucket] += 1
        historical_event_count += 1

    # ---------------------------------------------------------
    # OUTPUT
    # ---------------------------------------------------------

    output = pd.DataFrame(
        {
            "event_id": df[
                "event_id"
            ].to_numpy(),

            "event_timestamp": df[
                "event_timestamp"
            ].to_numpy(),

            "event_hour": df[
                "event_hour"
            ].to_numpy(),

            "event_weekday": df[
                "event_weekday"
            ].to_numpy(),

            "historical_temporal_count":
                historical_temporal_count,

            "historical_temporal_mean":
                historical_temporal_mean,

            "historical_temporal_median":
                historical_temporal_median,

            "historical_temporal_std":
                historical_temporal_std,

            "historical_temporal_min":
                historical_temporal_min,

            "historical_temporal_max":
                historical_temporal_max,

            "historical_temporal_p25":
                historical_temporal_p25,

            "historical_temporal_p75":
                historical_temporal_p75,

            "historical_temporal_p90":
                historical_temporal_p90,

            "historical_temporal_p95":
                historical_temporal_p95,

            "temporal_activity_ratio":
                temporal_activity_ratio,

            "temporal_baseline_available":
                temporal_baseline_available,
        }
    )

    return output[
        OUTPUT_COLUMNS
    ].copy()


def build_temporal_baseline_summary(
    baseline: pd.DataFrame,
) -> pd.DataFrame:

    validate_temporal_baseline_output(
        baseline
    )

    summary = (
        baseline
        .groupby(
            [
                "event_weekday",
                "event_hour",
            ],
            dropna=False,
        )
        .agg(
            event_count=(
                "event_id",
                "count",
            ),

            mean_activity_ratio=(
                "temporal_activity_ratio",
                "mean",
            ),

            median_activity_ratio=(
                "temporal_activity_ratio",
                "median",
            ),

            baseline_available=(
                "temporal_baseline_available",
                "sum",
            ),
        )
        .reset_index()
    )

    summary[
        "event_ratio"
    ] = (
        summary["event_count"]
        / len(baseline)
    )

    return summary.sort_values(
        "event_count",
        ascending=False,
    ).reset_index(drop=True)


def validate_temporal_baseline_output(
    output: pd.DataFrame,
) -> None:

    if not isinstance(
        output,
        pd.DataFrame,
    ):
        raise TypeError(
            "Output must be a pandas DataFrame."
        )

    missing = [
        c
        for c in OUTPUT_COLUMNS
        if c not in output.columns
    ]

    if missing:
        raise ValueError(
            f"Missing output columns: {missing}"
        )

    if output.empty:
        raise ValueError(
            "Temporal baseline output is empty."
        )

    if output[
        "event_id"
    ].duplicated().any():

        raise ValueError(
            "event_id must be unique."
        )

    if (
        output["event_hour"]
        .dropna()
        .between(0, 23)
        .all()
        is False
    ):
        raise ValueError(
            "event_hour must be between 0 and 23."
        )

    if (
        output["event_weekday"]
        .dropna()
        .between(0, 6)
        .all()
        is False
    ):
        raise ValueError(
            "event_weekday must be between 0 and 6."
        )

    count_columns = [
        "historical_temporal_count",
    ]

    for column in count_columns:

        if (
            output[column] < 0
        ).any():

            raise ValueError(
                f"{column} cannot be negative."
            )

    percentile_columns = [
        "historical_temporal_p25",
        "historical_temporal_p75",
        "historical_temporal_p90",
        "historical_temporal_p95",
    ]

    for column in percentile_columns:

        values = output[
            column
        ].dropna()

        if (
            values < 0
        ).any():

            raise ValueError(
                f"{column} cannot be negative."
            )

    ratio = output[
        "temporal_activity_ratio"
    ].dropna()

    if (
        ratio < 0
    ).any():

        raise ValueError(
            "temporal_activity_ratio "
            "cannot be negative."
        )