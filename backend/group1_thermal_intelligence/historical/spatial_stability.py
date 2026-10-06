from __future__ import annotations

from collections import defaultdict
from math import cos, radians

import numpy as np
import pandas as pd


# ============================================================
# INPUT / OUTPUT SCHEMAS
# ============================================================

REQUIRED_EVENT_COLUMNS = [
    "event_id",
    "start_time",
    "mean_latitude",
    "mean_longitude",
]


OUTPUT_COLUMNS = [
    "event_id",
    "historical_spatial_event_count",
    "historical_spatial_location_count",
    "historical_spatial_mean_distance_km",
    "historical_spatial_median_distance_km",
    "historical_spatial_p95_distance_km",
    "historical_spatial_stability_score",
    "historical_spatial_stability_category",
]


# ============================================================
# VALIDATION
# ============================================================

def validate_historical_spatial_stability_input(
    events: pd.DataFrame,
) -> None:
    """
    Validate input dataframe for historical spatial stability.
    """

    if not isinstance(events, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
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
            "mean_latitude contains no valid values."
        )

    if longitude.isna().all():
        raise ValueError(
            "mean_longitude contains no valid values."
        )

    valid_latitude = latitude.dropna()

    if (
        (valid_latitude < -90).any()
        or (valid_latitude > 90).any()
    ):
        raise ValueError(
            "mean_latitude must be between -90 and 90."
        )

    valid_longitude = longitude.dropna()

    if (
        (valid_longitude < -180).any()
        or (valid_longitude > 180).any()
    ):
        raise ValueError(
            "mean_longitude must be between -180 and 180."
        )


# ============================================================
# HAVERSINE
# ============================================================

def _haversine_km(
    lat1,
    lon1,
    lat2,
    lon2,
):
    """
    Vectorized Haversine distance.

    Returns distance in kilometres.
    """

    earth_radius_km = 6371.0088

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(
        a,
        0.0,
        1.0,
    )

    return (
        2.0
        * earth_radius_km
        * np.arcsin(
            np.sqrt(a)
        )
    )


# ============================================================
# GRID HELPERS
# ============================================================

def _latitude_cell_size(
    radius_km: float,
) -> float:
    """
    Approximate latitude cell size in degrees.

    One degree latitude is approximately 111.2 km.
    """

    return radius_km / 111.2


def _longitude_cell_size(
    radius_km: float,
    latitude: float,
) -> float:
    """
    Approximate longitude cell size in degrees.

    Longitude spacing changes with latitude.
    """

    latitude_factor = max(
        abs(cos(radians(latitude))),
        0.05,
    )

    return radius_km / (
        111.2 * latitude_factor
    )


def _grid_key(
    latitude: float,
    longitude: float,
    radius_km: float,
):
    """
    Convert latitude/longitude into a spatial grid cell.

    The grid is only an indexing mechanism.
    Final matching is always performed using
    exact Haversine distance.
    """

    lat_size = _latitude_cell_size(
        radius_km
    )

    lat_index = int(
        np.floor(
            (latitude + 90.0)
            / lat_size
        )
    )

    lon_size = _longitude_cell_size(
        radius_km,
        latitude,
    )

    lon_index = int(
        np.floor(
            (longitude + 180.0)
            / lon_size
        )
    )

    return (
        lat_index,
        lon_index,
    )


def _candidate_grid_keys(
    latitude: float,
    longitude: float,
    radius_km: float,
):
    """
    Generate nearby grid cells that can contain
    points within radius_km.

    Exact distance filtering happens later.
    """

    lat_size = _latitude_cell_size(
        radius_km
    )

    center_lat_index = int(
        np.floor(
            (latitude + 90.0)
            / lat_size
        )
    )

    lon_size = _longitude_cell_size(
        radius_km,
        latitude,
    )

    center_lon_index = int(
        np.floor(
            (longitude + 180.0)
            / lon_size
        )
    )

    # A point within radius can only occur in
    # the immediate neighboring latitude cells.
    lat_offsets = (-1, 0, 1)

    # Longitude cell width is approximately radius_km,
    # so ±1 cell is sufficient for candidate retrieval.
    lon_offsets = (-1, 0, 1)

    for lat_offset in lat_offsets:

        for lon_offset in lon_offsets:

            yield (
                center_lat_index + lat_offset,
                center_lon_index + lon_offset,
            )


# ============================================================
# SCORE
# ============================================================

def _spatial_stability_score(
    p95_distance_km: float,
    radius_km: float,
) -> float:
    """
    Convert spatial spread into stability.

    0 km P95 distance:
        score = 1.0

    P95 distance >= radius:
        score = 0.0
    """

    if not np.isfinite(
        p95_distance_km
    ):
        return np.nan

    score = (
        1.0
        - (
            p95_distance_km
            / radius_km
        )
    )

    return float(
        np.clip(
            score,
            0.0,
            1.0,
        )
    )


def _spatial_stability_category(
    score: float,
) -> str:
    """
    Categorize historical spatial stability.
    """

    if not np.isfinite(score):
        return "insufficient"

    if score >= 0.75:
        return "high"

    if score >= 0.40:
        return "moderate"

    return "low"


# ============================================================
# MAIN FEATURE BUILDER
# ============================================================

def build_historical_spatial_stability(
    events: pd.DataFrame,
    radius_km: float = 5.0,
    history_window_days: int | None = None,
) -> pd.DataFrame:
    """
    Build historical spatial stability features.

    Historical events must satisfy:

        1. They occurred strictly before the current event.
        2. They are within radius_km of the current event.
        3. They are optionally restricted by history_window_days.

    Important:

        - Events at the exact same timestamp are NOT treated
          as historical events.
        - The current event is added to the spatial history
          only after its features are calculated.
        - Spatial grid is used only for candidate retrieval.
        - Final matching always uses Haversine distance.
        - This feature measures historical spatial behaviour.
        - It does NOT identify industrial facilities.
        - It does NOT prove persistence.
    """

    validate_historical_spatial_stability_input(
        events
    )

    if radius_km <= 0:
        raise ValueError(
            "radius_km must be greater than zero."
        )

    if (
        history_window_days is not None
        and history_window_days <= 0
    ):
        raise ValueError(
            "history_window_days must be "
            "greater than zero or None."
        )

    # --------------------------------------------------------
    # Prepare input
    # --------------------------------------------------------

    df = events[
        [
            "event_id",
            "start_time",
            "mean_latitude",
            "mean_longitude",
        ]
    ].copy()

    df["event_timestamp"] = pd.to_datetime(
        df["start_time"],
        errors="coerce",
    )

    df["latitude"] = pd.to_numeric(
        df["mean_latitude"],
        errors="coerce",
    )

    df["longitude"] = pd.to_numeric(
        df["mean_longitude"],
        errors="coerce",
    )

    # --------------------------------------------------------
    # Sort chronologically.
    #
    # event_id provides deterministic ordering inside the
    # same timestamp, but same-timestamp events are processed
    # as one batch later and therefore cannot leak into history.
    # --------------------------------------------------------

    df = df.sort_values(
        [
            "event_timestamp",
            "event_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(df)

    # --------------------------------------------------------
    # NumPy arrays
    # --------------------------------------------------------

    event_ids = df[
        "event_id"
    ].to_numpy()

    timestamps = df[
        "event_timestamp"
    ].to_numpy()

    latitudes = df[
        "latitude"
    ].to_numpy(
        dtype=np.float64
    )

    longitudes = df[
        "longitude"
    ].to_numpy(
        dtype=np.float64
    )

    # --------------------------------------------------------
    # Output arrays
    # --------------------------------------------------------

    historical_event_count = np.zeros(
        n,
        dtype=np.int32,
    )

    historical_location_count = np.zeros(
        n,
        dtype=np.int32,
    )

    historical_mean_distance = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_median_distance = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    historical_p95_distance = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    stability_score = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    # --------------------------------------------------------
    # Spatial history.
    #
    # Each grid cell contains:
    #
    # [
    #     timestamp,
    #     latitude,
    #     longitude,
    #     coordinate_id
    # ]
    #
    # Only previous timestamps are inserted.
    # --------------------------------------------------------

    spatial_history = defaultdict(list)

    # --------------------------------------------------------
    # Timestamp groups
    #
    # This guarantees strict-before semantics.
    # --------------------------------------------------------

    timestamp_values = (
        df["event_timestamp"]
        .astype("int64")
        .to_numpy()
    )

    group_starts = np.r_[
        0,
        np.flatnonzero(
            timestamp_values[1:]
            != timestamp_values[:-1]
        ) + 1,
    ]

    group_ends = np.r_[
        group_starts[1:],
        n,
    ]

    # --------------------------------------------------------
    # Process timestamp groups.
    # --------------------------------------------------------

    for group_start, group_end in zip(
        group_starts,
        group_ends,
    ):

        # ----------------------------------------------------
        # Current timestamp
        # ----------------------------------------------------

        current_timestamp = timestamps[
            group_start
        ]

        # ----------------------------------------------------
        # Process every event in this timestamp group.
        #
        # IMPORTANT:
        # No current group event is inserted into history
        # until the entire group has been processed.
        # ----------------------------------------------------

        for i in range(
            group_start,
            group_end,
        ):

            current_lat = latitudes[i]
            current_lon = longitudes[i]

            if (
                not np.isfinite(
                    current_lat
                )
                or not np.isfinite(
                    current_lon
                )
            ):
                continue

            # ------------------------------------------------
            # Candidate grid cells
            # ------------------------------------------------

            candidate_records = []

            for grid_key in _candidate_grid_keys(
                current_lat,
                current_lon,
                radius_km,
            ):

                records = spatial_history.get(
                    grid_key
                )

                if records:
                    candidate_records.extend(
                        records
                    )

            if not candidate_records:
                continue

            # ------------------------------------------------
            # Optional time window
            # ------------------------------------------------

            if history_window_days is not None:

                cutoff = (
                    pd.Timestamp(
                        current_timestamp
                    )
                    - pd.Timedelta(
                        days=history_window_days
                    )
                )

                candidate_records = [
                    record
                    for record in candidate_records
                    if record[0] >= cutoff
                ]

                if not candidate_records:
                    continue

            # ------------------------------------------------
            # Convert candidate coordinates to arrays
            # ------------------------------------------------

            previous_latitudes = np.asarray(
                [
                    record[1]
                    for record in candidate_records
                ],
                dtype=np.float64,
            )

            previous_longitudes = np.asarray(
                [
                    record[2]
                    for record in candidate_records
                ],
                dtype=np.float64,
            )

            # ------------------------------------------------
            # Exact Haversine distance.
            # ------------------------------------------------

            distances = _haversine_km(
                current_lat,
                current_lon,
                previous_latitudes,
                previous_longitudes,
            )

            valid_mask = (
                np.isfinite(distances)
                & (
                    distances
                    <= radius_km
                )
            )

            if not valid_mask.any():
                continue

            distances = distances[
                valid_mask
            ]

            valid_previous_latitudes = (
                previous_latitudes[
                    valid_mask
                ]
            )

            valid_previous_longitudes = (
                previous_longitudes[
                    valid_mask
                ]
            )

            # ------------------------------------------------
            # Historical event count
            # ------------------------------------------------

            historical_event_count[i] = (
                distances.size
            )

            # ------------------------------------------------
            # Distance statistics
            # ------------------------------------------------

            historical_mean_distance[i] = (
                np.mean(
                    distances
                )
            )

            historical_median_distance[i] = (
                np.median(
                    distances
                )
            )

            historical_p95_distance[i] = (
                np.percentile(
                    distances,
                    95,
                )
            )

            # ------------------------------------------------
            # Historical unique locations
            #
            # Rounded to 5 decimal places (~1 m scale).
            # This prevents tiny floating-point differences
            # from creating artificial unique locations.
            # ------------------------------------------------

            unique_locations = set(
                zip(
                    np.round(
                        valid_previous_latitudes,
                        5,
                    ),
                    np.round(
                        valid_previous_longitudes,
                        5,
                    ),
                )
            )

            historical_location_count[i] = (
                len(
                    unique_locations
                )
            )

            # ------------------------------------------------
            # Stability score
            # ------------------------------------------------

            stability_score[i] = (
                _spatial_stability_score(
                    historical_p95_distance[i],
                    radius_km,
                )
            )

        # ----------------------------------------------------
        # Add the CURRENT timestamp group to history only
        # AFTER all events in the group have been processed.
        # ----------------------------------------------------

        for i in range(
            group_start,
            group_end,
        ):

            current_lat = latitudes[i]
            current_lon = longitudes[i]

            if (
                not np.isfinite(
                    current_lat
                )
                or not np.isfinite(
                    current_lon
                )
            ):
                continue

            grid_key = _grid_key(
                current_lat,
                current_lon,
                radius_km,
            )

            spatial_history[
                grid_key
            ].append(
                (
                    current_timestamp,
                    current_lat,
                    current_lon,
                    event_ids[i],
                )
            )

    # ========================================================
    # CATEGORIES
    # ========================================================

    stability_category = np.array(
        [
            _spatial_stability_category(
                score
            )
            for score in stability_score
        ],
        dtype=object,
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    output = pd.DataFrame(
        {
            "event_id": event_ids,

            "historical_spatial_event_count":
                historical_event_count,

            "historical_spatial_location_count":
                historical_location_count,

            "historical_spatial_mean_distance_km":
                historical_mean_distance,

            "historical_spatial_median_distance_km":
                historical_median_distance,

            "historical_spatial_p95_distance_km":
                historical_p95_distance,

            "historical_spatial_stability_score":
                stability_score,

            "historical_spatial_stability_category":
                stability_category,
        }
    )

    return output[
        OUTPUT_COLUMNS
    ].copy()


# ============================================================
# SUMMARY
# ============================================================

def build_historical_spatial_stability_summary(
    spatial_stability: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build category-level summary statistics.
    """

    validate_historical_spatial_stability_output(
        spatial_stability
    )

    summary = (
        spatial_stability
        .groupby(
            "historical_spatial_stability_category",
            dropna=False,
        )
        .agg(
            event_count=(
                "event_id",
                "count",
            ),

            mean_stability_score=(
                "historical_spatial_stability_score",
                "mean",
            ),

            median_stability_score=(
                "historical_spatial_stability_score",
                "median",
            ),

            mean_distance_km=(
                "historical_spatial_mean_distance_km",
                "mean",
            ),

            median_distance_km=(
                "historical_spatial_median_distance_km",
                "median",
            ),

            mean_historical_event_count=(
                "historical_spatial_event_count",
                "mean",
            ),

            median_historical_event_count=(
                "historical_spatial_event_count",
                "median",
            ),
        )
        .reset_index()
    )

    summary["event_ratio"] = (
        summary["event_count"]
        / len(spatial_stability)
    )

    return summary.sort_values(
        "event_count",
        ascending=False,
    ).reset_index(drop=True)


# ============================================================
# OUTPUT VALIDATION
# ============================================================

def validate_historical_spatial_stability_output(
    output: pd.DataFrame,
) -> None:
    """
    Validate historical spatial stability output.
    """

    if not isinstance(
        output,
        pd.DataFrame,
    ):
        raise TypeError(
            "Output must be a pandas DataFrame."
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

    if output.empty:
        raise ValueError(
            "Output DataFrame is empty."
        )

    if output[
        "event_id"
    ].duplicated().any():

        raise ValueError(
            "event_id must be unique."
        )

    numeric_columns = [
        "historical_spatial_event_count",
        "historical_spatial_location_count",
        "historical_spatial_mean_distance_km",
        "historical_spatial_median_distance_km",
        "historical_spatial_p95_distance_km",
        "historical_spatial_stability_score",
    ]

    for column in numeric_columns:

        if not pd.api.types.is_numeric_dtype(
            output[column]
        ):
            raise ValueError(
                f"{column} must be numeric."
            )

    # --------------------------------------------------------
    # Count validation
    # --------------------------------------------------------

    count_columns = [
        "historical_spatial_event_count",
        "historical_spatial_location_count",
    ]

    for column in count_columns:

        values = output[
            column
        ].dropna()

        if (
            values < 0
        ).any():

            raise ValueError(
                f"{column} cannot contain negative values."
            )

    # --------------------------------------------------------
    # Distance validation
    # --------------------------------------------------------

    distance_columns = [
        "historical_spatial_mean_distance_km",
        "historical_spatial_median_distance_km",
        "historical_spatial_p95_distance_km",
    ]

    for column in distance_columns:

        values = output[
            column
        ].dropna()

        if (
            values < 0
        ).any():

            raise ValueError(
                f"{column} cannot contain negative values."
            )

    # --------------------------------------------------------
    # Stability score validation
    # --------------------------------------------------------

    scores = output[
        "historical_spatial_stability_score"
    ].dropna()

    if (
        (scores < 0).any()
        or (scores > 1).any()
    ):

        raise ValueError(
            "historical_spatial_stability_score "
            "must be between 0 and 1."
        )

    # --------------------------------------------------------
    # Category validation
    # --------------------------------------------------------

    valid_categories = {
        "high",
        "moderate",
        "low",
        "insufficient",
    }

    actual_categories = set(
        output[
            "historical_spatial_stability_category"
        ]
        .dropna()
        .unique()
    )

    if not actual_categories.issubset(
        valid_categories
    ):

        raise ValueError(
            "Invalid historical spatial "
            "stability category."
        )

    # --------------------------------------------------------
    # Logical consistency
    # --------------------------------------------------------

    no_history = (
        output[
            "historical_spatial_event_count"
        ]
        == 0
    )

    if output.loc[
        no_history,
        "historical_spatial_stability_score",
    ].notna().any():

        raise ValueError(
            "Events with no historical spatial "
            "matches cannot have a stability score."
        )