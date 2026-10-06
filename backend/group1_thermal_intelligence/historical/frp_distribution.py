from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "event_id",
    "start_time",
    "mean_frp",
}


OUTPUT_COLUMNS = [
    "event_id",
    "historical_frp_count",
    "historical_frp_mean",
    "historical_frp_median",
    "historical_frp_std",
    "historical_frp_min",
    "historical_frp_max",
    "historical_frp_range",
    "historical_frp_p25",
    "historical_frp_p50",
    "historical_frp_p75",
    "historical_frp_p90",
    "historical_frp_p95",
    "historical_frp_p99",
    "historical_frp_cv",
    "current_frp_percentile",
    "frp_distribution_category",
]


def _validate_input(df: pd.DataFrame) -> None:

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = REQUIRED_COLUMNS.difference(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df["event_id"].duplicated().any():
        raise ValueError(
            "Input must contain exactly one row per event."
        )

    if not pd.api.types.is_datetime64_any_dtype(
        df["start_time"]
    ):
        raise TypeError(
            "'start_time' must be a pandas datetime column."
        )


def _distribution_category(
    percentile: float,
    historical_count: int,
) -> str:

    if historical_count == 0 or pd.isna(percentile):
        return "insufficient_history"

    if percentile <= 25:
        return "low"

    if percentile <= 50:
        return "normal"

    if percentile <= 75:
        return "elevated"

    if percentile <= 95:
        return "high"

    return "extreme"


def _prepare_data(
    df: pd.DataFrame,
    spatial_precision: int,
) -> pd.DataFrame:

    columns = [
        "event_id",
        "start_time",
        "mean_frp",
    ]

    if "mean_latitude" in df.columns:
        columns.append("mean_latitude")

    if "mean_longitude" in df.columns:
        columns.append("mean_longitude")

    data = df[columns].copy()

    data["start_time"] = pd.to_datetime(
        data["start_time"],
        errors="coerce",
    )

    data["mean_frp"] = pd.to_numeric(
        data["mean_frp"],
        errors="coerce",
    ).clip(lower=0)

    if "mean_latitude" not in data.columns:
        data["mean_latitude"] = np.nan

    if "mean_longitude" not in data.columns:
        data["mean_longitude"] = np.nan

    data["mean_latitude"] = pd.to_numeric(
        data["mean_latitude"],
        errors="coerce",
    )

    data["mean_longitude"] = pd.to_numeric(
        data["mean_longitude"],
        errors="coerce",
    )

    valid = (
        data["mean_latitude"].notna()
        & data["mean_longitude"].notna()
    )

    data["location_bucket"] = pd.Series(
        pd.NA,
        index=data.index,
        dtype="string",
    )

    data.loc[valid, "location_bucket"] = (
        data.loc[valid, "mean_latitude"]
        .round(spatial_precision)
        .astype("string")
        + "_"
        + data.loc[valid, "mean_longitude"]
        .round(spatial_precision)
        .astype("string")
    )

    return data


def _empty_result(
    event_ids: np.ndarray,
) -> pd.DataFrame:

    n = len(event_ids)

    return pd.DataFrame(
        {
            "event_id": event_ids,

            "historical_frp_count":
                np.zeros(n, dtype=np.int64),

            "historical_frp_mean":
                np.full(n, np.nan),

            "historical_frp_median":
                np.full(n, np.nan),

            "historical_frp_std":
                np.full(n, np.nan),

            "historical_frp_min":
                np.full(n, np.nan),

            "historical_frp_max":
                np.full(n, np.nan),

            "historical_frp_range":
                np.full(n, np.nan),

            "historical_frp_p25":
                np.full(n, np.nan),

            "historical_frp_p50":
                np.full(n, np.nan),

            "historical_frp_p75":
                np.full(n, np.nan),

            "historical_frp_p90":
                np.full(n, np.nan),

            "historical_frp_p95":
                np.full(n, np.nan),

            "historical_frp_p99":
                np.full(n, np.nan),

            "historical_frp_cv":
                np.full(n, np.nan),

            "current_frp_percentile":
                np.full(n, np.nan),

            "frp_distribution_category":
                np.full(
                    n,
                    "insufficient_history",
                    dtype=object,
                ),
        }
    )


def _process_group_optimized(
    group: pd.DataFrame,
    history_window_days: Optional[int],
) -> pd.DataFrame:
    """
    Exact FRP historical distribution calculation.

    Historical semantics:
        - same spatial bucket
        - only strictly earlier events
        - finite FRP values only

    Optimization:
        - no per-event DataFrame slicing
        - no per-event np.sort()
        - sorted historical FRP values are maintained
          incrementally for percentile/rank calculations
        - rolling-window removal is handled incrementally
    """

    group = group.sort_values(
        ["start_time", "event_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(group)

    event_ids = group["event_id"].to_numpy()

    times = (
        group["start_time"]
        .dt.as_unit("ns")
        .astype("int64")
        .to_numpy(dtype=np.int64)
    )

    frps = group["mean_frp"].to_numpy(
        dtype=np.float64
    )

    finite = np.isfinite(frps)

    # ---------------------------------------------------------
    # Output arrays
    # ---------------------------------------------------------

    historical_count = np.zeros(
        n,
        dtype=np.int64,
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

    historical_range = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    p25 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    p50 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    p75 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    p90 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    p95 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    p99 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    cv = np.full(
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
    # Historical state
    #
    # We maintain a sorted NumPy array.
    #
    # NOTE:
    # np.insert/delete still create arrays, but avoids the much
    # more expensive repeated DataFrame extraction and sorting.
    #
    # This is primarily a correctness-preserving optimization.
    # ---------------------------------------------------------

    sorted_history = np.empty(
        0,
        dtype=np.float64,
    )

    history_values = []

    left_pointer = 0

    # Incremental sum / sum of squares
    running_sum = 0.0
    running_sum_sq = 0.0

    # ---------------------------------------------------------
    # Event processing
    # ---------------------------------------------------------

    for i in range(n):

        # -----------------------------------------------------
        # Remove values outside rolling history window
        # -----------------------------------------------------

        if history_window_days is not None:

            window_start = (
                times[i]
                - int(history_window_days)
                * 86_400_000_000_000
            )

            while (
                left_pointer < i
                and times[left_pointer] < window_start
            ):

                old_frp = frps[left_pointer]

                if np.isfinite(old_frp):

                    # Remove from sorted history.
                    remove_idx = np.searchsorted(
                        sorted_history,
                        old_frp,
                        side="left",
                    )

                    if (
                        remove_idx
                        < len(sorted_history)
                    ):

                        sorted_history = np.delete(
                            sorted_history,
                            remove_idx,
                        )

                    running_sum -= old_frp
                    running_sum_sq -= (
                        old_frp * old_frp
                    )

                left_pointer += 1

        # -----------------------------------------------------
        # Current event sees historical state BEFORE itself
        # -----------------------------------------------------

        count = len(sorted_history)

        if count > 0:

            historical_count[i] = count

            mean_value = (
                running_sum / count
            )

            historical_mean[i] = mean_value

            variance = (
                running_sum_sq / count
                - mean_value * mean_value
            )

            variance = max(
                variance,
                0.0,
            )

            std_value = np.sqrt(
                variance
            )

            historical_std[i] = std_value

            historical_min[i] = (
                sorted_history[0]
            )

            historical_max[i] = (
                sorted_history[-1]
            )

            historical_range[i] = (
                historical_max[i]
                - historical_min[i]
            )

            # -------------------------------------------------
            # Exact NumPy percentile definition
            #
            # np.percentile uses linear interpolation.
            # We reproduce that behavior using the sorted array.
            # -------------------------------------------------

            percentile_values = np.percentile(
                sorted_history,
                [
                    25,
                    50,
                    75,
                    90,
                    95,
                    99,
                ],
            )

            (
                p25[i],
                p50[i],
                p75[i],
                p90[i],
                p95[i],
                p99[i],
            ) = percentile_values

            if mean_value > 0:

                cv[i] = (
                    std_value
                    / mean_value
                )

            # -------------------------------------------------
            # Exact equivalent of:
            #
            # mean(historical <= current) * 100
            #
            # side="right" preserves <= semantics.
            # -------------------------------------------------

            current_frp = frps[i]

            if np.isfinite(current_frp):

                rank = np.searchsorted(
                    sorted_history,
                    current_frp,
                    side="right",
                )

                current_percentile[i] = (
                    rank / count * 100.0
                )

        # -----------------------------------------------------
        # Add current event to historical state AFTER
        # calculating its features.
        # -----------------------------------------------------

        current_frp = frps[i]

        if np.isfinite(current_frp):

            insert_idx = np.searchsorted(
                sorted_history,
                current_frp,
                side="right",
            )

            sorted_history = np.insert(
                sorted_history,
                insert_idx,
                current_frp,
            )

            running_sum += current_frp

            running_sum_sq += (
                current_frp * current_frp
            )

    # ---------------------------------------------------------
    # Categories
    # ---------------------------------------------------------

    categories = np.empty(
        n,
        dtype=object,
    )

    for i in range(n):

        categories[i] = _distribution_category(
            current_percentile[i],
            int(historical_count[i]),
        )

    return pd.DataFrame(
        {
            "event_id": event_ids,

            "historical_frp_count":
                historical_count,

            "historical_frp_mean":
                historical_mean,

            "historical_frp_median":
                historical_median,

            "historical_frp_std":
                historical_std,

            "historical_frp_min":
                historical_min,

            "historical_frp_max":
                historical_max,

            "historical_frp_range":
                historical_range,

            "historical_frp_p25":
                p25,

            "historical_frp_p50":
                p50,

            "historical_frp_p75":
                p75,

            "historical_frp_p90":
                p90,

            "historical_frp_p95":
                p95,

            "historical_frp_p99":
                p99,

            "historical_frp_cv":
                cv,

            "current_frp_percentile":
                current_percentile,

            "frp_distribution_category":
                categories,
        }
    )


def build_frp_distribution(
    df: pd.DataFrame,
    spatial_precision: int = 2,
    history_window_days: Optional[int] = None,
) -> pd.DataFrame:

    _validate_input(df)

    if history_window_days is not None:

        if not isinstance(
            history_window_days,
            (int, np.integer),
        ):
            raise TypeError(
                "'history_window_days' must be an integer or None."
            )

        if history_window_days <= 0:
            raise ValueError(
                "'history_window_days' must be greater than 0."
            )

    data = _prepare_data(
        df,
        spatial_precision,
    )

    result_parts = []

    valid_data = data[
        data["location_bucket"].notna()
    ]

    # ---------------------------------------------------------
    # Process spatial buckets
    # ---------------------------------------------------------

    for _, group in valid_data.groupby(
        "location_bucket",
        sort=False,
    ):

        result_parts.append(
            _process_group_optimized(
                group,
                history_window_days,
            )
        )

    # ---------------------------------------------------------
    # Missing coordinates
    # ---------------------------------------------------------

    invalid_data = data[
        data["location_bucket"].isna()
    ]

    if not invalid_data.empty:

        result_parts.append(
            _empty_result(
                invalid_data[
                    "event_id"
                ].to_numpy()
            )
        )

    if not result_parts:

        return pd.DataFrame(
            columns=OUTPUT_COLUMNS
        )

    result = pd.concat(
        result_parts,
        ignore_index=True,
    )

    # ---------------------------------------------------------
    # Restore original event order
    # ---------------------------------------------------------

    result = df[
        ["event_id"]
    ].merge(
        result,
        on="event_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    return result[
        OUTPUT_COLUMNS
    ]