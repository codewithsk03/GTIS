import pandas as pd
import numpy as np


def calculate_activity_history(
    event_duration: pd.DataFrame,
    spatial_extent: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate historical activity features for thermal events.

    Historical activity is calculated at an approximately 1 km
    spatial bucket and uses only events occurring BEFORE the
    current event start time.

    Events sharing the same start_time are treated as occurring
    simultaneously. Therefore, they do not count each other
    as historical activity.

    Parameters
    ----------
    event_duration : pd.DataFrame
        Event-level thermal and temporal information.

    spatial_extent : pd.DataFrame
        Event-level spatial centroid information.

    Returns
    -------
    pd.DataFrame
        One row per event containing historical activity features.
    """

    # ---------------------------------------------------------
    # Required columns
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # Keep only required columns
    # ---------------------------------------------------------

    duration = event_duration[
        required_duration
    ].copy()

    spatial = spatial_extent[
        required_spatial
    ].copy()

    # ---------------------------------------------------------
    # Merge
    # ---------------------------------------------------------

    df = duration.merge(
        spatial,
        on="event_id",
        how="left",
        sort=False,
        validate="one_to_one",
    )

    # ---------------------------------------------------------
    # Type conversion
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # Remove invalid records
    # ---------------------------------------------------------

    df = df.dropna(
        subset=[
            "event_id",
            "start_time",
            "centroid_latitude",
            "centroid_longitude",
        ]
    )

    valid_coordinates = (
        df["centroid_latitude"].between(-90, 90)
        & df["centroid_longitude"].between(-180, 180)
    )

    df = df[valid_coordinates].copy()

    if df.empty:
        raise ValueError(
            "No valid event records available."
        )

    # ---------------------------------------------------------
    # Location bucket
    # ---------------------------------------------------------

    df["location_lat"] = (
        df["centroid_latitude"] * 100
    ).round() / 100

    df["location_lon"] = (
        df["centroid_longitude"] * 100
    ).round() / 100

    df["location_key"] = (
        df["location_lat"].astype(str)
        + "_"
        + df["location_lon"].astype(str)
    )

    # ---------------------------------------------------------
    # Sort by location and time
    # ---------------------------------------------------------

    df = df.sort_values(
        ["location_key", "start_time", "event_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    # ---------------------------------------------------------
    # NumPy arrays
    # ---------------------------------------------------------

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

    observation_values = (
        df["observation_count"]
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )

    n = len(df)

    # ---------------------------------------------------------
    # Output arrays
    # ---------------------------------------------------------

    historical_event_count = np.zeros(
        n,
        dtype=np.int32,
    )

    historical_frp_sum = np.zeros(
        n,
        dtype=np.float64,
    )

    historical_observation_count = np.zeros(
        n,
        dtype=np.float64,
    )

    # ---------------------------------------------------------
    # Location boundaries
    # ---------------------------------------------------------

    _, location_starts = np.unique(
        location_values,
        return_index=True,
    )

    location_ends = np.append(
        location_starts[1:],
        n,
    )

    # ---------------------------------------------------------
    # Historical activity calculation
    # ---------------------------------------------------------

    for start_idx, end_idx in zip(
        location_starts,
        location_ends,
    ):

        times = time_values[
            start_idx:end_idx
        ]

        frps = frp_values[
            start_idx:end_idx
        ]

        observations = observation_values[
            start_idx:end_idx
        ]

        group_size = len(times)

        if group_size == 0:
            continue

        # -----------------------------------------------------
        # Find first event index for each unique timestamp
        # -----------------------------------------------------

        unique_time_starts = np.r_[
            0,
            np.flatnonzero(
                times[1:] != times[:-1]
            ) + 1,
        ]

        # -----------------------------------------------------
        # Cumulative values
        # -----------------------------------------------------

        cumulative_events = np.arange(
            group_size,
            dtype=np.int64,
        )

        cumulative_frp = np.empty(
            group_size + 1,
            dtype=np.float64,
        )

        cumulative_frp[0] = 0.0

        np.cumsum(
            frps,
            out=cumulative_frp[1:],
        )

        cumulative_observations = np.empty(
            group_size + 1,
            dtype=np.float64,
        )

        cumulative_observations[0] = 0.0

        np.cumsum(
            observations,
            out=cumulative_observations[1:],
        )

        # -----------------------------------------------------
        # For each timestamp group:
        #
        # history = everything BEFORE this timestamp
        # -----------------------------------------------------

        unique_time_ends = np.r_[
            unique_time_starts[1:],
            group_size,
        ]

        for group_start, group_end in zip(
            unique_time_starts,
            unique_time_ends,
        ):

            historical_count = group_start

            historical_sum = cumulative_frp[
                group_start
            ]

            historical_obs = cumulative_observations[
                group_start
            ]

            historical_event_count[
                start_idx + group_start:
                start_idx + group_end
            ] = historical_count

            historical_frp_sum[
                start_idx + group_start:
                start_idx + group_end
            ] = historical_sum

            historical_observation_count[
                start_idx + group_start:
                start_idx + group_end
            ] = historical_obs

    # ---------------------------------------------------------
    # Historical averages
    # ---------------------------------------------------------

    historical_mean_frp = np.divide(
        historical_frp_sum,
        historical_event_count,
        out=np.zeros(
            n,
            dtype=np.float64,
        ),
        where=historical_event_count > 0,
    )

    historical_mean_observations = np.divide(
        historical_observation_count,
        historical_event_count,
        out=np.zeros(
            n,
            dtype=np.float64,
        ),
        where=historical_event_count > 0,
    )

    # ---------------------------------------------------------
    # Build result
    # ---------------------------------------------------------

    result = pd.DataFrame(
        {
            "event_id": df[
                "event_id"
            ].to_numpy(),

            "start_time": df[
                "start_time"
            ].to_numpy(),

            "location_key": df[
                "location_key"
            ].to_numpy(),

            "location_lat": df[
                "location_lat"
            ].to_numpy(),

            "location_lon": df[
                "location_lon"
            ].to_numpy(),

            "historical_event_count":
                historical_event_count,

            "historical_frp_sum":
                historical_frp_sum,

            "historical_mean_frp":
                historical_mean_frp,

            "historical_observation_count":
                historical_observation_count,

            "historical_mean_observations_per_event":
                historical_mean_observations,
        }
    )

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    if len(result) != len(df):
        raise RuntimeError(
            "Activity-history output row count does not "
            "match the input event count."
        )

    if result["event_id"].nunique() != len(result):
        raise RuntimeError(
            "Activity-history output contains duplicate event IDs."
        )

    if (
        result["historical_event_count"] < 0
    ).any():
        raise RuntimeError(
            "Historical event count contains negative values."
        )

    if (
        result["historical_frp_sum"] < 0
    ).any():
        raise RuntimeError(
            "Historical FRP sum contains negative values."
        )

    return result