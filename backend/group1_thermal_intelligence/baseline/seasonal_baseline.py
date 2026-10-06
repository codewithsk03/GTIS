"""
Seasonal Baseline
-----------------
Builds historical seasonal expectations for thermal events.

Purpose
-------
Compare each thermal event against historical activity observed
during the same seasonal period and spatial location.

Important
---------
This module provides historical contextual baseline evidence.

It does NOT:
- establish causality,
- prove an event is a fire,
- prove industrial attribution,
- predict future fires.

Historical observations are strictly earlier than the current event.
Events occurring at the same timestamp are excluded from history.

No future observations are used in any baseline calculation.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

REQUIRED_EVENT_COLUMNS = [
    "event_id",
    "start_time",
    "mean_latitude",
    "mean_longitude",
]

OUTPUT_COLUMNS = [
    "event_id",
    "event_timestamp",
    "event_month",
    "season",
    "seasonal_period",
    "historical_seasonal_event_count",
    "historical_seasonal_frp_mean",
    "historical_seasonal_frp_median",
    "historical_seasonal_frp_std",
    "historical_seasonal_frp_p25",
    "historical_seasonal_frp_p75",
    "historical_seasonal_frp_p90",
    "historical_seasonal_frp_p95",
    "current_frp",
    "seasonal_frp_percentile",
    "seasonal_frp_deviation_from_median",
    "seasonal_frp_deviation_from_p95",
    "seasonal_activity_ratio",
    "seasonal_baseline_available",
    "seasonal_baseline_category",
]


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_seasonal_baseline_input(
    events: pd.DataFrame,
) -> None:
    """
    Validate input event dataframe.
    """

    if not isinstance(events, pd.DataFrame):
        raise TypeError(
            "events must be a pandas DataFrame"
        )

    missing = [
        column
        for column in REQUIRED_EVENT_COLUMNS
        if column not in events.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if events.empty:
        raise ValueError(
            "Input dataframe is empty"
        )

    if events["event_id"].duplicated().any():
        raise ValueError(
            "event_id must be unique"
        )


def validate_seasonal_baseline_output(
    output: pd.DataFrame,
) -> None:
    """
    Validate generated seasonal baseline output.
    """

    if not isinstance(output, pd.DataFrame):
        raise TypeError(
            "output must be a pandas DataFrame"
        )

    missing = [
        column
        for column in OUTPUT_COLUMNS
        if column not in output.columns
    ]

    if missing:
        raise ValueError(
            f"Missing output columns: {missing}"
        )

    if output["event_id"].duplicated().any():
        raise ValueError(
            "event_id must be unique in output"
        )

    if output["season"].isna().any():
        raise ValueError(
            "season contains missing values"
        )

    if output["seasonal_period"].isna().any():
        raise ValueError(
            "seasonal_period contains missing values"
        )

    percentile = output[
        "seasonal_frp_percentile"
    ]

    valid_percentile = percentile.dropna()

    if not valid_percentile.empty:

        if (
            (valid_percentile < 0)
            | (valid_percentile > 100)
        ).any():

            raise ValueError(
                "seasonal_frp_percentile must be between 0 and 100"
            )

    activity_ratio = output[
        "seasonal_activity_ratio"
    ]

    valid_activity_ratio = (
        activity_ratio.dropna()
    )

    if not valid_activity_ratio.empty:

        if (
            valid_activity_ratio < 0
        ).any():

            raise ValueError(
                "seasonal_activity_ratio cannot be negative"
            )


# ---------------------------------------------------------------------
# Seasonal definitions
# ---------------------------------------------------------------------

def classify_season(
    month: int,
) -> str:
    """
    Classify calendar month.

    DJF  -> winter
    MAM  -> pre_monsoon
    JJAS -> monsoon
    ON   -> post_monsoon
    """

    month = int(month)

    if month in (12, 1, 2):
        return "winter"

    if month in (3, 4, 5):
        return "pre_monsoon"

    if month in (6, 7, 8, 9):
        return "monsoon"

    if month in (10, 11):
        return "post_monsoon"

    raise ValueError(
        f"Invalid month: {month}"
    )


def classify_seasonal_period(
    month: int,
) -> str:
    """
    Return seasonal period code.
    """

    month = int(month)

    if month in (12, 1, 2):
        return "DJF"

    if month in (3, 4, 5):
        return "MAM"

    if month in (6, 7, 8, 9):
        return "JJAS"

    if month in (10, 11):
        return "ON"

    raise ValueError(
        f"Invalid month: {month}"
    )


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def _safe_divide(
    numerator: np.ndarray,
    denominator: np.ndarray,
) -> np.ndarray:
    """
    Element-wise safe division.
    """

    numerator = np.asarray(
        numerator,
        dtype=float,
    )

    denominator = np.asarray(
        denominator,
        dtype=float,
    )

    result = np.full(
        numerator.shape,
        np.nan,
        dtype=float,
    )

    valid = (
        np.isfinite(numerator)
        & np.isfinite(denominator)
        & (denominator != 0)
    )

    result[valid] = (
        numerator[valid]
        / denominator[valid]
    )

    return result


def _midrank_percentile(
    history_values: np.ndarray,
    current_value: float,
) -> float:
    """
    Calculate percentile using mid-rank tie handling.

    Formula
    -------
    (
        count(<x)
        + 0.5 * count(==x)
    )
    / N
    * 100
    """

    if not np.isfinite(current_value):
        return np.nan

    values = np.asarray(
        history_values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    values = np.sort(values)

    left = np.searchsorted(
        values,
        current_value,
        side="left",
    )

    right = np.searchsorted(
        values,
        current_value,
        side="right",
    )

    return (
        (
            left
            + 0.5 * (right - left)
        )
        / len(values)
        * 100.0
    )


def _categorize_percentile(
    percentile: np.ndarray,
) -> np.ndarray:
    """
    Convert FRP percentile into categories.
    """

    result = np.full(
        len(percentile),
        "insufficient",
        dtype=object,
    )

    finite = np.isfinite(
        percentile
    )

    result[
        finite
        & (percentile <= 25)
    ] = "low"

    result[
        finite
        & (percentile > 25)
        & (percentile <= 50)
    ] = "normal"

    result[
        finite
        & (percentile > 50)
        & (percentile <= 75)
    ] = "elevated"

    result[
        finite
        & (percentile > 75)
        & (percentile <= 95)
    ] = "high"

    result[
        finite
        & (percentile > 95)
    ] = "extreme"

    return result


# ---------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------

def build_seasonal_baseline(
    events: pd.DataFrame,
    frp_column: Optional[str] = None,
    spatial_precision: int = 2,
    history_window_days: Optional[int] = None,
) -> pd.DataFrame:
    """
    Build historical seasonal baseline.

    Parameters
    ----------
    events:
        Event-level dataframe.

    frp_column:
        Optional FRP column.

        If None, the function tries:
            mean_frp
            frp_mean
            max_frp

    spatial_precision:
        Decimal precision used for spatial buckets.

    history_window_days:
        Optional historical lookback window.

        None:
            all historical observations.

        Positive integer:
            only observations within the specified
            number of previous days.

    Returns
    -------
    pandas.DataFrame
        One row per input event.
    """

    # -------------------------------------------------------------
    # Validate
    # -------------------------------------------------------------

    validate_seasonal_baseline_input(
        events
    )

    if not isinstance(
        spatial_precision,
        int,
    ):
        raise TypeError(
            "spatial_precision must be an integer"
        )

    if spatial_precision < 0:
        raise ValueError(
            "spatial_precision cannot be negative"
        )

    if history_window_days is not None:

        if not isinstance(
            history_window_days,
            int,
        ):
            raise TypeError(
                "history_window_days must be an integer or None"
            )

        if history_window_days <= 0:
            raise ValueError(
                "history_window_days must be > 0"
            )

    # -------------------------------------------------------------
    # Determine FRP column
    # -------------------------------------------------------------

    selected_frp_column = None

    if frp_column is not None:

        if frp_column not in events.columns:
            raise ValueError(
                f"FRP column '{frp_column}' not found"
            )

        selected_frp_column = (
            frp_column
        )

    else:

        for candidate in [
            "mean_frp",
            "frp_mean",
            "max_frp",
        ]:

            if candidate in events.columns:

                selected_frp_column = (
                    candidate
                )

                break

    # -------------------------------------------------------------
    # Select columns exactly once
    # -------------------------------------------------------------

    selected_columns = list(
        REQUIRED_EVENT_COLUMNS
    )

    if selected_frp_column is not None:

        if (
            selected_frp_column
            not in selected_columns
        ):

            selected_columns.append(
                selected_frp_column
            )

    df = events[
        selected_columns
    ].copy()

    # -------------------------------------------------------------
    # Timestamp
    # -------------------------------------------------------------

    df["event_timestamp"] = pd.to_datetime(
        df["start_time"],
        errors="coerce",
    )

    if df[
        "event_timestamp"
    ].isna().any():

        raise ValueError(
            "start_time contains invalid timestamps"
        )

    # -------------------------------------------------------------
    # Current FRP
    # -------------------------------------------------------------

    if selected_frp_column is not None:

        df["current_frp"] = pd.to_numeric(
            df[
                selected_frp_column
            ],
            errors="coerce",
        )

    else:

        df["current_frp"] = np.nan

    # -------------------------------------------------------------
    # Seasonal classification
    # -------------------------------------------------------------

    df["event_month"] = (
        df[
            "event_timestamp"
        ].dt.month
    )

    df["season"] = (
        df[
            "event_month"
        ].map(
            classify_season
        )
    )

    df["seasonal_period"] = (
        df[
            "event_month"
        ].map(
            classify_seasonal_period
        )
    )

    # -------------------------------------------------------------
    # Spatial bucket
    # -------------------------------------------------------------

    df["latitude_bucket"] = (
        pd.to_numeric(
            df["mean_latitude"],
            errors="coerce",
        )
        .round(
            spatial_precision
        )
    )

    df["longitude_bucket"] = (
        pd.to_numeric(
            df["mean_longitude"],
            errors="coerce",
        )
        .round(
            spatial_precision
        )
    )

    # -------------------------------------------------------------
    # Sort chronologically.
    #
    # event_id is used as deterministic tie-breaker.
    # -------------------------------------------------------------

    df = df.sort_values(
        [
            "event_timestamp",
            "event_id",
        ],
        kind="mergesort",
    ).reset_index(
        drop=True
    )

    n = len(df)

    timestamps = (
        df[
            "event_timestamp"
        ]
        .astype("int64")
        .to_numpy()
    )

    lat_bucket = (
        df[
            "latitude_bucket"
        ].to_numpy()
    )

    lon_bucket = (
        df[
            "longitude_bucket"
        ].to_numpy()
    )

    seasons = (
        df[
            "season"
        ].to_numpy()
    )

    current_frp = (
        df[
            "current_frp"
        ]
        .to_numpy(
            dtype=float
        )
    )

    # -------------------------------------------------------------
    # Output arrays
    # -------------------------------------------------------------

    historical_count = np.zeros(
        n,
        dtype=np.int64,
    )

    historical_mean = np.full(
        n,
        np.nan,
        dtype=float,
    )

    historical_median = np.full(
        n,
        np.nan,
        dtype=float,
    )

    historical_std = np.full(
        n,
        np.nan,
        dtype=float,
    )

    historical_p25 = np.full(
        n,
        np.nan,
        dtype=float,
    )

    historical_p75 = np.full(
        n,
        np.nan,
        dtype=float,
    )

    historical_p90 = np.full(
        n,
        np.nan,
        dtype=float,
    )

    historical_p95 = np.full(
        n,
        np.nan,
        dtype=float,
    )

    seasonal_percentile = np.full(
        n,
        np.nan,
        dtype=float,
    )

    seasonal_activity_ratio = np.full(
        n,
        np.nan,
        dtype=float,
    )

    # -------------------------------------------------------------
    # FRP history
    #
    # Key:
    #     (lat_bucket, lon_bucket, season)
    #
    # Value:
    #     deque[(timestamp, FRP)]
    #
    # Only PREVIOUS timestamps exist in this structure when
    # calculating the current event.
    # -------------------------------------------------------------

    frp_history = {}

    # -------------------------------------------------------------
    # Activity history
    #
    # Key:
    #     (lat_bucket, lon_bucket)
    #
    # Value:
    #     {
    #         "entries": deque[(timestamp, season)],
    #         "season_counts": {season: count}
    #     }
    #
    # Again, current timestamp is inserted ONLY after it has
    # been evaluated.
    # -------------------------------------------------------------

    activity_history = {}

    # -------------------------------------------------------------
    # Lookback window
    # -------------------------------------------------------------

    history_window_ns = None

    if history_window_days is not None:

        history_window_ns = (
            history_window_days
            * 24
            * 60
            * 60
            * 1_000_000_000
        )

    # -------------------------------------------------------------
    # Chronological processing
    # -------------------------------------------------------------

    i = 0

    while i < n:

        timestamp = timestamps[i]

        # ---------------------------------------------------------
        # Find all events having exactly the same timestamp.
        # ---------------------------------------------------------

        j = i + 1

        while (
            j < n
            and timestamps[j] == timestamp
        ):
            j += 1

        # =========================================================
        # STEP 1
        # Read historical FRP.
        #
        # Current timestamp has NOT been inserted.
        # =========================================================

        for idx in range(i, j):

            key = (
                lat_bucket[idx],
                lon_bucket[idx],
                seasons[idx],
            )

            values = frp_history.get(
                key
            )

            if values is None:
                continue

            # -----------------------------------------------------
            # Remove old FRP observations when a lookback window
            # is requested.
            # -----------------------------------------------------

            if history_window_ns is not None:

                cutoff = (
                    timestamp
                    - history_window_ns
                )

                while (
                    values
                    and values[0][0] < cutoff
                ):

                    values.popleft()

            if len(values) == 0:
                continue

            historical_values = np.asarray(
                [
                    value
                    for _, value
                    in values
                ],
                dtype=float,
            )

            historical_values = (
                historical_values[
                    np.isfinite(
                        historical_values
                    )
                ]
            )

            if len(
                historical_values
            ) == 0:

                continue

            # -----------------------------------------------------
            # Historical FRP statistics
            # -----------------------------------------------------

            historical_count[idx] = (
                len(
                    historical_values
                )
            )

            historical_mean[idx] = (
                np.mean(
                    historical_values
                )
            )

            historical_median[idx] = (
                np.median(
                    historical_values
                )
            )

            historical_std[idx] = (
                np.std(
                    historical_values
                )
            )

            historical_p25[idx] = (
                np.percentile(
                    historical_values,
                    25,
                )
            )

            historical_p75[idx] = (
                np.percentile(
                    historical_values,
                    75,
                )
            )

            historical_p90[idx] = (
                np.percentile(
                    historical_values,
                    90,
                )
            )

            historical_p95[idx] = (
                np.percentile(
                    historical_values,
                    95,
                )
            )

            # -----------------------------------------------------
            # Historical FRP percentile
            # -----------------------------------------------------

            seasonal_percentile[idx] = (
                _midrank_percentile(
                    historical_values,
                    current_frp[idx],
                )
            )

        # =========================================================
        # STEP 2
        # Read historical seasonal activity.
        #
        # No current timestamp events have been inserted yet.
        # =========================================================

        for idx in range(i, j):

            location_key = (
                lat_bucket[idx],
                lon_bucket[idx],
            )

            state = activity_history.get(
                location_key
            )

            if state is None:
                continue

            entries = state[
                "entries"
            ]

            season_counts = state[
                "season_counts"
            ]

            # -----------------------------------------------------
            # Remove old activity observations.
            # -----------------------------------------------------

            if history_window_ns is not None:

                cutoff = (
                    timestamp
                    - history_window_ns
                )

                while (
                    entries
                    and entries[0][0] < cutoff
                ):

                    old_timestamp, old_season = (
                        entries.popleft()
                    )

                    old_count = (
                        season_counts.get(
                            old_season,
                            0,
                        )
                    )

                    if old_count <= 1:

                        season_counts.pop(
                            old_season,
                            None,
                        )

                    else:

                        season_counts[
                            old_season
                        ] = (
                            old_count - 1
                        )

            total_history = len(
                entries
            )

            same_season_history = (
                season_counts.get(
                    seasons[idx],
                    0,
                )
            )

            # -----------------------------------------------------
            # STRICT historical seasonal activity ratio
            #
            # same-season historical events
            # --------------------------------
            # all historical events
            #
            # No future events.
            # No same-timestamp events.
            # -----------------------------------------------------

            if total_history > 0:

                seasonal_activity_ratio[
                    idx
                ] = (
                    same_season_history
                    / total_history
                )

        # =========================================================
        # STEP 3
        # Insert current timestamp into FRP history.
        #
        # This happens AFTER all events at this timestamp have
        # been evaluated.
        # =========================================================

        for idx in range(i, j):

            value = current_frp[idx]

            if not np.isfinite(value):
                continue

            key = (
                lat_bucket[idx],
                lon_bucket[idx],
                seasons[idx],
            )

            if key not in frp_history:

                frp_history[key] = (
                    deque()
                )

            frp_history[key].append(
                (
                    timestamp,
                    float(value),
                )
            )

        # =========================================================
        # STEP 4
        # Insert current timestamp into activity history.
        # =========================================================

        for idx in range(i, j):

            location_key = (
                lat_bucket[idx],
                lon_bucket[idx],
            )

            if (
                location_key
                not in activity_history
            ):

                activity_history[
                    location_key
                ] = {
                    "entries": deque(),
                    "season_counts": {},
                }

            state = activity_history[
                location_key
            ]

            entries = state[
                "entries"
            ]

            season_counts = state[
                "season_counts"
            ]

            current_season = (
                seasons[idx]
            )

            entries.append(
                (
                    timestamp,
                    current_season,
                )
            )

            season_counts[
                current_season
            ] = (
                season_counts.get(
                    current_season,
                    0,
                )
                + 1
            )

        i = j

    # -----------------------------------------------------------------
    # Derived FRP deviations
    # -----------------------------------------------------------------

    deviation_from_median = (
        _safe_divide(
            current_frp
            - historical_median,
            historical_median,
        )
    )

    deviation_from_p95 = (
        _safe_divide(
            current_frp
            - historical_p95,
            historical_p95,
        )
    )

    # -----------------------------------------------------------------
    # Availability
    # -----------------------------------------------------------------

    seasonal_baseline_available = (
        historical_count > 0
    )

    # -----------------------------------------------------------------
    # Category
    # -----------------------------------------------------------------

    seasonal_baseline_category = (
        _categorize_percentile(
            seasonal_percentile
        )
    )

    # -----------------------------------------------------------------
    # Build output
    # -----------------------------------------------------------------

    output = pd.DataFrame(
        {
            "event_id": (
                df[
                    "event_id"
                ].to_numpy()
            ),

            "event_timestamp": (
                df[
                    "event_timestamp"
                ].to_numpy()
            ),

            "event_month": (
                df[
                    "event_month"
                ].to_numpy()
            ),

            "season": (
                df[
                    "season"
                ].to_numpy()
            ),

            "seasonal_period": (
                df[
                    "seasonal_period"
                ].to_numpy()
            ),

            "historical_seasonal_event_count":
                historical_count,

            "historical_seasonal_frp_mean":
                historical_mean,

            "historical_seasonal_frp_median":
                historical_median,

            "historical_seasonal_frp_std":
                historical_std,

            "historical_seasonal_frp_p25":
                historical_p25,

            "historical_seasonal_frp_p75":
                historical_p75,

            "historical_seasonal_frp_p90":
                historical_p90,

            "historical_seasonal_frp_p95":
                historical_p95,

            "current_frp":
                current_frp,

            "seasonal_frp_percentile":
                seasonal_percentile,

            "seasonal_frp_deviation_from_median":
                deviation_from_median,

            "seasonal_frp_deviation_from_p95":
                deviation_from_p95,

            "seasonal_activity_ratio":
                seasonal_activity_ratio,

            "seasonal_baseline_available":
                seasonal_baseline_available,

            "seasonal_baseline_category":
                seasonal_baseline_category,
        }
    )

    # -----------------------------------------------------------------
    # Restore original input order.
    # -----------------------------------------------------------------

    output = (
        output
        .set_index("event_id")
        .loc[
            events[
                "event_id"
            ].to_numpy()
        ]
        .reset_index()
    )

    output = output[
        OUTPUT_COLUMNS
    ]

    # -----------------------------------------------------------------
    # Final validation
    # -----------------------------------------------------------------

    validate_seasonal_baseline_output(
        output
    )

    return output


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def build_seasonal_baseline_summary(
    output: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create compact seasonal baseline summary.
    """

    validate_seasonal_baseline_output(
        output
    )

    summary = (
        output
        .groupby(
            [
                "season",
                "seasonal_period",
            ],
            dropna=False,
        )
        .agg(
            event_count=(
                "event_id",
                "count",
            ),

            baseline_available=(
                "seasonal_baseline_available",
                "sum",
            ),

            mean_historical_count=(
                "historical_seasonal_event_count",
                "mean",
            ),

            mean_seasonal_percentile=(
                "seasonal_frp_percentile",
                "mean",
            ),

            mean_activity_ratio=(
                "seasonal_activity_ratio",
                "mean",
            ),
        )
        .reset_index()
    )

    return summary