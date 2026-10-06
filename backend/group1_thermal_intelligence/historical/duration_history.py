from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_EVENT_COLUMNS = [
    "event_id",
    "start_time",
    "duration_minutes",
    "mean_latitude",
    "mean_longitude",
]


OUTPUT_COLUMNS = [
    "event_id",
    "event_timestamp",
    "current_duration_minutes",
    "historical_duration_count",
    "historical_duration_mean",
    "historical_duration_median",
    "historical_duration_std",
    "historical_duration_min",
    "historical_duration_max",
    "historical_duration_p25",
    "historical_duration_p75",
    "historical_duration_p90",
    "historical_duration_p95",
    "historical_duration_cv",
    "current_duration_percentile",
    "duration_deviation_from_median",
    "duration_deviation_from_p95",
    "duration_category",
]


def validate_duration_history_input(
    events: pd.DataFrame,
) -> None:

    if not isinstance(events, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    missing = [
        c
        for c in REQUIRED_EVENT_COLUMNS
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
            "start_time does not contain valid timestamps."
        )

    duration = pd.to_numeric(
        events["duration_minutes"],
        errors="coerce",
    )

    if duration.isna().all():
        raise ValueError(
            "duration_minutes does not contain valid values."
        )

    if (duration.dropna() < 0).any():
        raise ValueError(
            "duration_minutes cannot be negative."
        )

    latitude = pd.to_numeric(
        events["mean_latitude"],
        errors="coerce",
    )

    longitude = pd.to_numeric(
        events["mean_longitude"],
        errors="coerce",
    )

    if latitude.isna().all():
        raise ValueError(
            "mean_latitude does not contain valid values."
        )

    if longitude.isna().all():
        raise ValueError(
            "mean_longitude does not contain valid values."
        )


def _percentile_rank_midrank(
    historical_values: np.ndarray,
    current_value: float,
) -> float:

    if (
        historical_values.size == 0
        or not np.isfinite(current_value)
    ):
        return np.nan

    values = historical_values[
        np.isfinite(historical_values)
    ]

    if values.size == 0:
        return np.nan

    less = np.count_nonzero(
        values < current_value
    )

    equal = np.count_nonzero(
        values == current_value
    )

    return float(
        (
            less
            + 0.5 * equal
        )
        / values.size
        * 100.0
    )


def _duration_category(
    percentile: pd.Series,
) -> pd.Series:

    conditions = [
        percentile.isna(),
        percentile <= 25,
        percentile <= 50,
        percentile <= 75,
        percentile <= 95,
        percentile > 95,
    ]

    choices = [
        "insufficient",
        "short",
        "normal",
        "elevated",
        "long",
        "extreme",
    ]

    return pd.Series(
        np.select(
            conditions,
            choices,
            default="insufficient",
        ),
        index=percentile.index,
        dtype="object",
    )


def build_duration_history_features(
    events: pd.DataFrame,
    spatial_precision: int = 2,
    history_window_days: int | None = None,
) -> pd.DataFrame:
    """
    Build historical duration features for thermal events.

    Historical reference events must satisfy:

    1. Same spatial bucket.
    2. Strictly earlier event timestamp.
    3. Optional historical lookback window.

    The current event is never included in its own history.

    Duration represents the duration of an individual thermal
    event. It is not persistence duration.

    Percentile uses mid-rank handling for ties.
    """

    validate_duration_history_input(events)

    df = events[
        [
            "event_id",
            "start_time",
            "duration_minutes",
            "mean_latitude",
            "mean_longitude",
        ]
    ].copy()

    df["event_timestamp"] = pd.to_datetime(
        df["start_time"],
        errors="coerce",
    )

    df["current_duration_minutes"] = pd.to_numeric(
        df["duration_minutes"],
        errors="coerce",
    )

    df["mean_latitude"] = pd.to_numeric(
        df["mean_latitude"],
        errors="coerce",
    )

    df["mean_longitude"] = pd.to_numeric(
        df["mean_longitude"],
        errors="coerce",
    )

    # ---------------------------------------------------------
    # Spatial bucket
    # ---------------------------------------------------------

    df["lat_bucket"] = (
        df["mean_latitude"]
        .round(spatial_precision)
    )

    df["lon_bucket"] = (
        df["mean_longitude"]
        .round(spatial_precision)
    )

    df["spatial_key"] = list(
        zip(
            df["lat_bucket"],
            df["lon_bucket"],
        )
    )

    # ---------------------------------------------------------
    # Chronological order
    # ---------------------------------------------------------

    df = df.sort_values(
        [
            "event_timestamp",
            "event_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(df)

    durations = df[
        "current_duration_minutes"
    ].to_numpy(
        dtype=np.float64
    )

    timestamps = df[
        "event_timestamp"
    ].to_numpy()

    spatial_keys = df[
        "spatial_key"
    ].to_numpy(
        dtype=object
    )

    # ---------------------------------------------------------
    # Output arrays
    # ---------------------------------------------------------

    historical_count = np.zeros(
        n,
        dtype=np.int32,
    )

    historical_mean = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_median = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_std = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_min = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_max = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_p25 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_p75 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_p90 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_p95 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_cv = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    current_percentile = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    # ---------------------------------------------------------
    # Per-spatial-bucket history
    #
    # Each bucket stores its historical durations.
    # ---------------------------------------------------------

    history = {}

    for i in range(n):

        key = spatial_keys[i]

        current_time = timestamps[i]

        current_duration = durations[i]

        values = history.get(key)

        # -----------------------------------------------------
        # Apply optional lookback
        # -----------------------------------------------------

        if (
            values is not None
            and history_window_days is not None
            and pd.notna(current_time)
        ):

            cutoff = (
                pd.Timestamp(current_time)
                - pd.Timedelta(
                    days=history_window_days
                )
            )

            values = [
                item
                for item in values
                if item[0] >= cutoff
            ]

            history[key] = values

        # -----------------------------------------------------
        # Historical statistics
        # -----------------------------------------------------

        if values:

            hist = np.asarray(
                [
                    item[1]
                    for item in values
                    if np.isfinite(item[1])
                ],
                dtype=np.float64,
            )

            if hist.size > 0:

                historical_count[i] = (
                    hist.size
                )

                historical_mean[i] = (
                    np.mean(hist)
                )

                historical_median[i] = (
                    np.median(hist)
                )

                historical_std[i] = (
                    np.std(
                        hist,
                        ddof=0,
                    )
                )

                historical_min[i] = (
                    np.min(hist)
                )

                historical_max[i] = (
                    np.max(hist)
                )

                historical_p25[i] = (
                    np.percentile(
                        hist,
                        25,
                    )
                )

                historical_p75[i] = (
                    np.percentile(
                        hist,
                        75,
                    )
                )

                historical_p90[i] = (
                    np.percentile(
                        hist,
                        90,
                    )
                )

                historical_p95[i] = (
                    np.percentile(
                        hist,
                        95,
                    )
                )

                if historical_mean[i] > 0:

                    historical_cv[i] = (
                        historical_std[i]
                        / historical_mean[i]
                    )

                current_percentile[i] = (
                    _percentile_rank_midrank(
                        hist,
                        current_duration,
                    )
                )

        # -----------------------------------------------------
        # IMPORTANT:
        # Current event is added AFTER calculating its
        # historical features.
        # -----------------------------------------------------

        if np.isfinite(current_duration):

            if key not in history:
                history[key] = []

            history[key].append(
                (
                    current_time,
                    current_duration,
                )
            )

    # ---------------------------------------------------------
    # Deviations
    # ---------------------------------------------------------

    duration_deviation_from_median = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    duration_deviation_from_p95 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    valid_median = (
        np.isfinite(durations)
        & np.isfinite(
            historical_median
        )
    )

    nonzero_median = (
        valid_median
        & (
            historical_median
            != 0
        )
    )

    duration_deviation_from_median[
        nonzero_median
    ] = (
        (
            durations[nonzero_median]
            - historical_median[
                nonzero_median
            ]
        )
        / historical_median[
            nonzero_median
        ]
    )

    # When both current and historical median are zero,
    # relative deviation is defined as 0.
    zero_median = (
        valid_median
        & (
            historical_median
            == 0
        )
        & (
            durations
            == 0
        )
    )

    duration_deviation_from_median[
        zero_median
    ] = 0.0

    valid_p95 = (
        np.isfinite(durations)
        & np.isfinite(
            historical_p95
        )
    )

    nonzero_p95 = (
        valid_p95
        & (
            historical_p95
            != 0
        )
    )

    duration_deviation_from_p95[
        nonzero_p95
    ] = (
        (
            durations[nonzero_p95]
            - historical_p95[
                nonzero_p95
            ]
        )
        / historical_p95[
            nonzero_p95
        ]
    )

    zero_p95 = (
        valid_p95
        & (
            historical_p95
            == 0
        )
        & (
            durations
            == 0
        )
    )

    duration_deviation_from_p95[
        zero_p95
    ] = 0.0

    # ---------------------------------------------------------
    # Category
    # ---------------------------------------------------------

    category = _duration_category(
        pd.Series(
            current_percentile
        )
    ).to_numpy()

    # ---------------------------------------------------------
    # Output
    # ---------------------------------------------------------

    output = pd.DataFrame(
        {
            "event_id": df[
                "event_id"
            ].to_numpy(),

            "event_timestamp": df[
                "event_timestamp"
            ].to_numpy(),

            "current_duration_minutes":
                durations,

            "historical_duration_count":
                historical_count,

            "historical_duration_mean":
                historical_mean,

            "historical_duration_median":
                historical_median,

            "historical_duration_std":
                historical_std,

            "historical_duration_min":
                historical_min,

            "historical_duration_max":
                historical_max,

            "historical_duration_p25":
                historical_p25,

            "historical_duration_p75":
                historical_p75,

            "historical_duration_p90":
                historical_p90,

            "historical_duration_p95":
                historical_p95,

            "historical_duration_cv":
                historical_cv,

            "current_duration_percentile":
                current_percentile,

            "duration_deviation_from_median":
                duration_deviation_from_median,

            "duration_deviation_from_p95":
                duration_deviation_from_p95,

            "duration_category":
                category,
        }
    )

    return output[
        OUTPUT_COLUMNS
    ].copy()


def build_duration_history_summary(
    duration_history: pd.DataFrame,
) -> pd.DataFrame:

    validate_duration_history_output(
        duration_history
    )

    summary = (
        duration_history
        .groupby(
            "duration_category",
            dropna=False,
        )
        .agg(
            event_count=(
                "event_id",
                "count",
            ),

            mean_current_duration=(
                "current_duration_minutes",
                "mean",
            ),

            median_current_duration=(
                "current_duration_minutes",
                "median",
            ),

            mean_percentile=(
                "current_duration_percentile",
                "mean",
            ),
        )
        .reset_index()
    )

    summary["event_ratio"] = (
        summary["event_count"]
        / len(duration_history)
    )

    return summary.sort_values(
        "event_count",
        ascending=False,
    ).reset_index(drop=True)


def validate_duration_history_output(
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
            "Duration history output is empty."
        )

    if output[
        "event_id"
    ].duplicated().any():

        raise ValueError(
            "event_id must be unique."
        )

    numeric_columns = [
        "current_duration_minutes",
        "historical_duration_count",
        "historical_duration_mean",
        "historical_duration_median",
        "historical_duration_std",
        "historical_duration_min",
        "historical_duration_max",
        "historical_duration_p25",
        "historical_duration_p75",
        "historical_duration_p90",
        "historical_duration_p95",
        "historical_duration_cv",
        "current_duration_percentile",
        "duration_deviation_from_median",
        "duration_deviation_from_p95",
    ]

    for column in numeric_columns:

        if not pd.api.types.is_numeric_dtype(
            output[column]
        ):
            raise ValueError(
                f"{column} must be numeric."
            )

    if (
        output[
            "historical_duration_count"
        ] < 0
    ).any():

        raise ValueError(
            "historical_duration_count "
            "cannot be negative."
        )

    positive_duration_columns = [
        "current_duration_minutes",
        "historical_duration_mean",
        "historical_duration_median",
        "historical_duration_std",
        "historical_duration_min",
        "historical_duration_max",
        "historical_duration_p25",
        "historical_duration_p75",
        "historical_duration_p90",
        "historical_duration_p95",
    ]

    for column in positive_duration_columns:

        values = output[
            column
        ].dropna()

        if (values < 0).any():

            raise ValueError(
                f"{column} cannot contain "
                "negative values."
            )

    percentile = output[
        "current_duration_percentile"
    ].dropna()

    if (
        (percentile < 0).any()
        or (percentile > 100).any()
    ):

        raise ValueError(
            "current_duration_percentile "
            "must be between 0 and 100."
        )

    valid_categories = {
        "short",
        "normal",
        "elevated",
        "long",
        "extreme",
        "insufficient",
    }

    actual_categories = set(
        output[
            "duration_category"
        ]
        .dropna()
        .unique()
    )

    if not actual_categories.issubset(
        valid_categories
    ):

        raise ValueError(
            "Invalid duration categories."
        )