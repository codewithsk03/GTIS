import pandas as pd
import numpy as np


def calculate_recurrence(
    event_duration: pd.DataFrame,
    spatial_extent: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate historical recurrence features for thermal events.

    Recurrence is measured using previous events occurring at the
    same approximately 1 km spatial location.

    Only events strictly before the current event time are used.
    The current event is never included in its own recurrence
    features.

    Parameters
    ----------
    event_duration : pd.DataFrame
        Event-level temporal and thermal information.

    spatial_extent : pd.DataFrame
        Event-level spatial centroid information.

    Returns
    -------
    pd.DataFrame
        One row per event containing recurrence features.
    """

    # ---------------------------------------------------------
    # Required columns
    # ---------------------------------------------------------

    required_duration = [
        "event_id",
        "start_time",
    ]

    required_spatial = [
        "event_id",
        "centroid_latitude",
        "centroid_longitude",
    ]

    missing_duration = [
        c
        for c in required_duration
        if c not in event_duration.columns
    ]

    missing_spatial = [
        c
        for c in required_spatial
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
    # Keep required columns
    # ---------------------------------------------------------

    duration = event_duration[
        required_duration
    ].copy()

    spatial = spatial_extent[
        required_spatial
    ].copy()

    # ---------------------------------------------------------
    # Merge temporal + spatial information
    # ---------------------------------------------------------

    df = duration.merge(
        spatial,
        on="event_id",
        how="left",
        sort=False,
    )

    # ---------------------------------------------------------
    # Type conversion
    # ---------------------------------------------------------

    df["start_time"] = pd.to_datetime(
        df["start_time"],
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
    #
    # Approximately 0.01 degree spatial bucket.
    #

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
    # Sort chronologically
    # ---------------------------------------------------------

    df = df.sort_values(
        ["location_key", "start_time"],
        kind="mergesort",
    ).reset_index(drop=True)

    # ---------------------------------------------------------
    # NumPy time representation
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

    n = len(df)

    # ---------------------------------------------------------
    # Output arrays
    # ---------------------------------------------------------

    recurrence_count = np.zeros(
        n,
        dtype=np.int32,
    )

    recurrence_frequency_per_year = np.zeros(
        n,
        dtype=np.float64,
    )

    average_recurrence_gap_days = np.zeros(
        n,
        dtype=np.float64,
    )

    minimum_recurrence_gap_days = np.zeros(
        n,
        dtype=np.float64,
    )

    maximum_recurrence_gap_days = np.zeros(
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
    # Process each location
    # ---------------------------------------------------------

    for start_idx, end_idx in zip(
        location_starts,
        location_ends,
    ):

        times = time_values[
            start_idx:end_idx
        ]

        group_size = len(times)

        if group_size <= 1:
            continue

        # -----------------------------------------------------
        # Previous-event count
        # -----------------------------------------------------
        #
        # Events with the exact same timestamp are not counted
        # as historical events.
        #

        previous_idx = np.arange(
            group_size,
            dtype=np.int32,
        )

        # Number of previous events with an earlier timestamp.
        first_current_idx = np.searchsorted(
            times,
            times,
            side="left",
        )

        recurrence_count[
            start_idx:end_idx
        ] = first_current_idx

        # -----------------------------------------------------
        # Gap between consecutive historical events
        # -----------------------------------------------------

        gap_days = np.zeros(
            group_size,
            dtype=np.float64,
        )

        if group_size > 1:

            time_difference = (
                np.diff(times)
                / (
                    24
                    * 60
                    * 60
                    * 1_000_000_000
                )
            )

            gap_days[1:] = time_difference

        # -----------------------------------------------------
        # Historical average gap
        # -----------------------------------------------------
        #
        # For event i, only gaps between events before i
        # are considered.
        #

        cumulative_gap = np.zeros(
            group_size,
            dtype=np.float64,
        )

        if group_size > 1:
            cumulative_gap[1:] = np.cumsum(
                gap_days[1:]
            )

        # Number of historical gaps before current event.
        historical_gap_count = np.maximum(
            previous_idx - 1,
            0,
        )

        average_gap = np.divide(
            cumulative_gap,
            historical_gap_count,
            out=np.zeros(
                group_size,
                dtype=np.float64,
            ),
            where=historical_gap_count > 0,
        )

        average_recurrence_gap_days[
            start_idx:end_idx
        ] = average_gap

        # -----------------------------------------------------
        # Minimum and maximum historical gaps
        # -----------------------------------------------------

        running_min_gap = np.zeros(
            group_size,
            dtype=np.float64,
        )

        running_max_gap = np.zeros(
            group_size,
            dtype=np.float64,
        )

        current_min = np.inf
        current_max = 0.0

        for i in range(1, group_size):

            gap = gap_days[i]

            current_min = min(
                current_min,
                gap,
            )

            current_max = max(
                current_max,
                gap,
            )

            running_min_gap[i] = (
                current_min
                if np.isfinite(current_min)
                else 0.0
            )

            running_max_gap[i] = current_max

        minimum_recurrence_gap_days[
            start_idx:end_idx
        ] = running_min_gap

        maximum_recurrence_gap_days[
            start_idx:end_idx
        ] = running_max_gap

        # -----------------------------------------------------
        # Recurrence frequency
        # -----------------------------------------------------
        #
        # Number of previous events divided by historical
        # observation period in years.
        #

        elapsed_days = (
            times
            - times[0]
        ) / (
            24
            * 60
            * 60
            * 1_000_000_000
        )

        elapsed_years = (
            elapsed_days / 365.25
        )

        recurrence_frequency = np.divide(
            previous_idx,
            elapsed_years,
            out=np.zeros(
                group_size,
                dtype=np.float64,
            ),
            where=elapsed_years > 0,
        )

        recurrence_frequency_per_year[
            start_idx:end_idx
        ] = recurrence_frequency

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

            "recurrence_count":
                recurrence_count,

            "recurrence_frequency_per_year":
                recurrence_frequency_per_year,

            "average_recurrence_gap_days":
                average_recurrence_gap_days,

            "minimum_recurrence_gap_days":
                minimum_recurrence_gap_days,

            "maximum_recurrence_gap_days":
                maximum_recurrence_gap_days,
        }
    )

    # ---------------------------------------------------------
    # Recurrence indicator
    # ---------------------------------------------------------

    result["is_recurrent"] = (
        result["recurrence_count"] > 0
    )

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    if len(result) != len(df):
        raise RuntimeError(
            "Recurrence output row count does not "
            "match the input event count."
        )

    return result