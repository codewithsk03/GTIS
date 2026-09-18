import pandas as pd
import numpy as np


def calculate_rolling_windows(
    event_duration: pd.DataFrame,
    spatial_extent: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate historical rolling-window activity features.

    Historical activity is strictly BEFORE the current event timestamp.

    Windows:
        - 1 day
        - 7 days
        - 30 days
        - 90 days

    Important:
        All events occurring at the exact same timestamp as the
        current event are excluded from historical calculations.
    """

    # ==============================================================
    # 1. Required columns
    # ==============================================================

    required_duration = [
        "event_id",
        "start_time",
        "mean_frp",
        "observation_count",
    ]

    required_spatial = [
        "event_id",
        "centroid_latitude",
        "centroid_longitude",
    ]

    missing_duration = [
        c for c in required_duration
        if c not in event_duration.columns
    ]

    missing_spatial = [
        c for c in required_spatial
        if c not in spatial_extent.columns
    ]

    if missing_duration:
        raise ValueError(
            f"Missing duration columns: {missing_duration}"
        )

    if missing_spatial:
        raise ValueError(
            f"Missing spatial columns: {missing_spatial}"
        )

    # ==============================================================
    # 2. Select required data
    # ==============================================================

    duration = event_duration[
        required_duration
    ].copy()

    spatial = spatial_extent[
        required_spatial
    ].copy()

    # ==============================================================
    # 3. Merge
    # ==============================================================

    df = duration.merge(
        spatial,
        on="event_id",
        how="left",
        sort=False,
        validate="one_to_one",
    )

    # ==============================================================
    # 4. Type conversion
    # ==============================================================

    df["start_time"] = pd.to_datetime(
        df["start_time"],
        errors="coerce",
    )

    df["mean_frp"] = pd.to_numeric(
        df["mean_frp"],
        errors="coerce",
    )

    df["observation_count"] = pd.to_numeric(
        df["observation_count"],
        errors="coerce",
    )

    df["centroid_latitude"] = pd.to_numeric(
        df["centroid_latitude"],
        errors="coerce",
    )

    df["centroid_longitude"] = pd.to_numeric(
        df["centroid_longitude"],
        errors="coerce",
    )

    # ==============================================================
    # 5. Remove invalid records
    # ==============================================================

    df = df.dropna(
        subset=[
            "event_id",
            "start_time",
            "centroid_latitude",
            "centroid_longitude",
        ]
    ).copy()

    valid_coordinates = (
        df["centroid_latitude"].between(-90, 90)
        & df["centroid_longitude"].between(-180, 180)
    )

    df = df.loc[valid_coordinates].copy()

    if df.empty:
        raise ValueError(
            "No valid event records available."
        )

    # ==============================================================
    # 6. Location bucket
    # ==============================================================

    df["location_lat"] = (
        np.round(
            df["centroid_latitude"].to_numpy() * 100
        ) / 100
    )

    df["location_lon"] = (
        np.round(
            df["centroid_longitude"].to_numpy() * 100
        ) / 100
    )

    df["location_key"] = (
        df["location_lat"].astype(str)
        + "_"
        + df["location_lon"].astype(str)
    )

    # ==============================================================
    # 7. Sort
    # ==============================================================

    df = df.sort_values(
        ["location_key", "start_time"],
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(df)

    # ==============================================================
    # 8. NumPy arrays
    # ==============================================================

    location_values = df[
        "location_key"
    ].to_numpy(dtype=object)

    time_values = (
    df["start_time"]
    .dt.as_unit("ns")
    .astype("int64")
    .to_numpy(dtype=np.int64)
    )

    frp_values = (
        df["mean_frp"]
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )

    # ==============================================================
    # 9. Output arrays
    # ==============================================================

    rolling_1d_event_count = np.zeros(
        n, dtype=np.int32
    )

    rolling_7d_event_count = np.zeros(
        n, dtype=np.int32
    )

    rolling_30d_event_count = np.zeros(
        n, dtype=np.int32
    )

    rolling_90d_event_count = np.zeros(
        n, dtype=np.int32
    )

    rolling_1d_frp = np.zeros(
        n, dtype=np.float64
    )

    rolling_7d_frp = np.zeros(
        n, dtype=np.float64
    )

    rolling_30d_frp = np.zeros(
        n, dtype=np.float64
    )

    rolling_90d_frp = np.zeros(
        n, dtype=np.float64
    )

    # ==============================================================
    # 10. Constants
    # ==============================================================

    DAY_NS = np.int64(
        24 * 60 * 60 * 1_000_000_000
    )

    # ==============================================================
    # 11. Find contiguous location groups
    # ==============================================================

    location_change = np.empty(
        n,
        dtype=bool,
    )

    location_change[0] = True

    if n > 1:
        location_change[1:] = (
            location_values[1:]
            != location_values[:-1]
        )

    group_starts = np.flatnonzero(
        location_change
    )

    group_ends = np.empty(
        len(group_starts),
        dtype=np.int64,
    )

    if len(group_starts) > 1:
        group_ends[:-1] = group_starts[1:]

    group_ends[-1] = n

    # ==============================================================
    # 12. Process each location
    # ==============================================================

    for group_start, group_end in zip(
        group_starts,
        group_ends,
    ):

        times = time_values[
            group_start:group_end
        ]

        frps = frp_values[
            group_start:group_end
        ]

        group_size = len(times)

        if group_size == 0:
            continue

        # ----------------------------------------------------------
        # Cumulative FRP
        # ----------------------------------------------------------

        cumulative_frp = np.zeros(
            group_size + 1,
            dtype=np.float64,
        )

        cumulative_frp[1:] = np.cumsum(
            frps
        )

        # ----------------------------------------------------------
        # RIGHT BOUNDARY
        #
        # First index having timestamp >= current timestamp.
        #
        # Therefore all observations at the current timestamp
        # are excluded.
        # ----------------------------------------------------------

        right_idx = np.searchsorted(
            times,
            times,
            side="left",
        )

        # ==========================================================
        # 1-DAY
        # ==========================================================

        start_1d = (
            times
            - np.int64(1) * DAY_NS
        )

        left_1d = np.searchsorted(
            times,
            start_1d,
            side="left",
        )

        count_1d = (
            right_idx - left_1d
        )

        frp_1d = (
            cumulative_frp[right_idx]
            - cumulative_frp[left_1d]
        )

        rolling_1d_event_count[
            group_start:group_end
        ] = count_1d

        rolling_1d_frp[
            group_start:group_end
        ] = frp_1d

        # ==========================================================
        # 7-DAY
        # ==========================================================

        start_7d = (
            times
            - np.int64(7) * DAY_NS
        )

        left_7d = np.searchsorted(
            times,
            start_7d,
            side="left",
        )

        count_7d = (
            right_idx - left_7d
        )

        frp_7d = (
            cumulative_frp[right_idx]
            - cumulative_frp[left_7d]
        )

        rolling_7d_event_count[
            group_start:group_end
        ] = count_7d

        rolling_7d_frp[
            group_start:group_end
        ] = frp_7d

        # ==========================================================
        # 30-DAY
        # ==========================================================

        start_30d = (
            times
            - np.int64(30) * DAY_NS
        )

        left_30d = np.searchsorted(
            times,
            start_30d,
            side="left",
        )

        count_30d = (
            right_idx - left_30d
        )

        frp_30d = (
            cumulative_frp[right_idx]
            - cumulative_frp[left_30d]
        )

        rolling_30d_event_count[
            group_start:group_end
        ] = count_30d

        rolling_30d_frp[
            group_start:group_end
        ] = frp_30d

        # ==========================================================
        # 90-DAY
        # ==========================================================

        start_90d = (
            times
            - np.int64(90) * DAY_NS
        )

        left_90d = np.searchsorted(
            times,
            start_90d,
            side="left",
        )

        count_90d = (
            right_idx - left_90d
        )

        frp_90d = (
            cumulative_frp[right_idx]
            - cumulative_frp[left_90d]
        )

        rolling_90d_event_count[
            group_start:group_end
        ] = count_90d

        rolling_90d_frp[
            group_start:group_end
        ] = frp_90d

    # ==============================================================
    # 13. Build result
    # ==============================================================

    result = pd.DataFrame(
        {
            "event_id":
                df["event_id"].to_numpy(),

            "start_time":
                df["start_time"].to_numpy(),

            "location_key":
                df["location_key"].to_numpy(),

            "location_lat":
                df["location_lat"].to_numpy(),

            "location_lon":
                df["location_lon"].to_numpy(),

            "rolling_1d_event_count":
                rolling_1d_event_count,

            "rolling_7d_event_count":
                rolling_7d_event_count,

            "rolling_30d_event_count":
                rolling_30d_event_count,

            "rolling_90d_event_count":
                rolling_90d_event_count,

            "rolling_1d_frp":
                rolling_1d_frp,

            "rolling_7d_frp":
                rolling_7d_frp,

            "rolling_30d_frp":
                rolling_30d_frp,

            "rolling_90d_frp":
                rolling_90d_frp,
        }
    )

    # ==============================================================
    # 14. Structural validation
    # ==============================================================

    if len(result) != len(df):
        raise RuntimeError(
            "Output row count does not match input."
        )

    if result["event_id"].nunique() != len(result):
        raise RuntimeError(
            "Duplicate event_id values found."
        )

    # ==============================================================
    # 15. Historical-window monotonicity
    # ==============================================================

    if not (
        result["rolling_1d_event_count"]
        <= result["rolling_7d_event_count"]
    ).all():
        raise RuntimeError(
            "1-day count exceeds 7-day count."
        )

    if not (
        result["rolling_7d_event_count"]
        <= result["rolling_30d_event_count"]
    ).all():
        raise RuntimeError(
            "7-day count exceeds 30-day count."
        )

    if not (
        result["rolling_30d_event_count"]
        <= result["rolling_90d_event_count"]
    ).all():
        raise RuntimeError(
            "30-day count exceeds 90-day count."
        )

    return result