
from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "event_id",
    "start_time",
    "end_time",
    "mean_latitude",
    "mean_longitude",
}


OUTPUT_COLUMNS = [
    "event_id",
    "persistence_observation_count",
    "persistence_first_seen",
    "persistence_last_seen",
    "persistence_duration_minutes",
    "persistence_duration_days",
    "persistence_location_count",
    "persistence_active_days",
    "persistence_active_day_ratio",
    "persistence_recurrence_rate",
    "persistence_spatial_stability",
    "is_persistent_source",
]


def _validate_input(
    df: pd.DataFrame,
) -> None:
    """
    Validate event-level input.

    Expected:
        One row per thermal event.

    Required columns:
        event_id
        start_time
        end_time
        mean_latitude
        mean_longitude
    """

    if not isinstance(
        df,
        pd.DataFrame,
    ):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    missing = REQUIRED_COLUMNS.difference(
        df.columns
    )

    if missing:
        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing)}"
        )

    if df["event_id"].duplicated().any():
        raise ValueError(
            "Input must contain exactly "
            "one row per event."
        )


def _validate_parameters(
    spatial_precision: int,
    minimum_observations: int,
    minimum_duration_days: float,
    minimum_active_days: int,
    minimum_active_day_ratio: float,
    spatial_stability_threshold_km: float,
) -> None:
    """
    Validate persistence parameters.
    """

    if not isinstance(
        spatial_precision,
        (int, np.integer),
    ):
        raise TypeError(
            "'spatial_precision' must be an integer."
        )

    if spatial_precision < 0:
        raise ValueError(
            "'spatial_precision' must be >= 0."
        )

    if minimum_observations < 1:
        raise ValueError(
            "'minimum_observations' must be >= 1."
        )

    if minimum_duration_days < 0:
        raise ValueError(
            "'minimum_duration_days' must be >= 0."
        )

    if minimum_active_days < 1:
        raise ValueError(
            "'minimum_active_days' must be >= 1."
        )

    if not 0 <= minimum_active_day_ratio <= 1:
        raise ValueError(
            "'minimum_active_day_ratio' "
            "must be between 0 and 1."
        )

    if spatial_stability_threshold_km < 0:
        raise ValueError(
            "'spatial_stability_threshold_km' "
            "must be >= 0."
        )


def _haversine_km(
    latitude_1: float,
    longitude_1: float,
    latitude_2: float,
    longitude_2: float,
) -> float:
    """
    Calculate great-circle distance between
    two geographic coordinates.

    Returns distance in kilometres.
    """

    if any(
        pd.isna(value)
        for value in [
            latitude_1,
            longitude_1,
            latitude_2,
            longitude_2,
        ]
    ):
        return np.nan

    earth_radius_km = 6371.0088

    lat1 = np.radians(
        latitude_1
    )

    lat2 = np.radians(
        latitude_2
    )

    delta_lat = np.radians(
        latitude_2 - latitude_1
    )

    delta_lon = np.radians(
        longitude_2 - longitude_1
    )

    a = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2.0) ** 2
    )

    a = np.clip(
        a,
        0.0,
        1.0,
    )

    c = 2.0 * np.arcsin(
        np.sqrt(a)
    )

    return float(
        earth_radius_km * c
    )


def _build_location_bucket(
    latitude: pd.Series,
    longitude: pd.Series,
    spatial_precision: int,
) -> pd.Series:
    """
    Build an approximate spatial bucket.

    The bucket is used to determine whether repeated
    thermal events occur in approximately the same
    geographic location.
    """

    valid = (
        latitude.notna()
        & longitude.notna()
    )

    buckets = pd.Series(
        pd.NA,
        index=latitude.index,
        dtype="string",
    )

    buckets.loc[valid] = (
        latitude.loc[valid]
        .round(spatial_precision)
        .astype("string")
        + "_"
        + longitude.loc[valid]
        .round(spatial_precision)
        .astype("string")
    )

    return buckets


def _calculate_spatial_stability(
    group: pd.DataFrame,
) -> float:
    """
    Calculate spatial stability of repeated events.

    Spatial stability is represented as:

        1 - normalized spatial spread

    where spatial spread is approximated using the
    maximum distance from the event centroid.

    The returned value is in [0, 1].

    Higher value:
        more spatially stable.

    Lower value:
        more spatially dispersed.
    """

    valid = group[
        group["mean_latitude"].notna()
        & group["mean_longitude"].notna()
    ]

    if valid.empty:
        return np.nan

    if len(valid) == 1:
        return 1.0

    centroid_latitude = float(
        valid["mean_latitude"].mean()
    )

    centroid_longitude = float(
        valid["mean_longitude"].mean()
    )

    distances = []

    for latitude, longitude in zip(
        valid["mean_latitude"].to_numpy(
            dtype=float
        ),
        valid["mean_longitude"].to_numpy(
            dtype=float
        ),
    ):
        distance = _haversine_km(
            latitude,
            longitude,
            centroid_latitude,
            centroid_longitude,
        )

        if np.isfinite(distance):
            distances.append(
                distance
            )

    if not distances:
        return np.nan

    max_distance = max(
        distances
    )

    # -----------------------------------------------------
    # 5 km is used as the reference spatial spread.
    #
    # This is an engineering threshold for persistence
    # characterization, NOT a universal fire-science
    # threshold.
    # -----------------------------------------------------
    reference_spread_km = 5.0

    stability = (
        1.0
        - (
            max_distance
            / reference_spread_km
        )
    )

    return float(
        np.clip(
            stability,
            0.0,
            1.0,
        )
    )


def build_persistent_source(
    df: pd.DataFrame,
    spatial_precision: int = 2,
    minimum_observations: int = 3,
    minimum_duration_days: float = 1.0,
    minimum_active_days: int = 2,
    minimum_active_day_ratio: float = 0.20,
    spatial_stability_threshold_km: float = 5.0,
) -> pd.DataFrame:
    """
    Identify persistent thermal-source candidates
    from event-level thermal observations.

    Persistence is based on repeated activity that is:

        1. Observed multiple times.
        2. Present across multiple dates.
        3. Sustained over a minimum time period.
        4. Spatially stable.

    IMPORTANT
    ---------
    This function identifies a persistent thermal-source
    pattern. It does NOT classify the source as:

        - industrial fire
        - gas flare
        - wildfire
        - agricultural fire

    Such classification belongs to later Group 1/Group 2/
    Group 3 stages.

    Parameters
    ----------
    df:
        Event-level dataframe.

    spatial_precision:
        Decimal precision used for geographic buckets.

        Default:
            2 decimal places.

    minimum_observations:
        Minimum number of thermal events required.

    minimum_duration_days:
        Minimum elapsed time between first and last
        observed event.

    minimum_active_days:
        Minimum number of distinct calendar days
        containing thermal activity.

    minimum_active_day_ratio:
        Minimum ratio of active days to the complete
        observed duration.

    spatial_stability_threshold_km:
        Maximum centroid spread used as an engineering
        stability threshold.

    Returns
    -------
    pd.DataFrame
        One row per input event containing persistence
        features shared by all events belonging to the
        same persistent source candidate.
    """

    _validate_input(
        df
    )

    _validate_parameters(
        spatial_precision,
        minimum_observations,
        minimum_duration_days,
        minimum_active_days,
        minimum_active_day_ratio,
        spatial_stability_threshold_km,
    )

    data = df[
        [
            "event_id",
            "start_time",
            "end_time",
            "mean_latitude",
            "mean_longitude",
        ]
    ].copy()

    # -----------------------------------------------------
    # Normalize timestamps
    # -----------------------------------------------------
    data["start_time"] = pd.to_datetime(
        data["start_time"],
        errors="coerce",
    )

    data["end_time"] = pd.to_datetime(
        data["end_time"],
        errors="coerce",
    )

    # -----------------------------------------------------
    # Normalize coordinates
    # -----------------------------------------------------
    data["mean_latitude"] = pd.to_numeric(
        data["mean_latitude"],
        errors="coerce",
    )

    data["mean_longitude"] = pd.to_numeric(
        data["mean_longitude"],
        errors="coerce",
    )

    # -----------------------------------------------------
    # Remove rows without event/time
    # -----------------------------------------------------
    data = data.dropna(
        subset=[
            "event_id",
            "start_time",
        ]
    ).copy()

    # -----------------------------------------------------
    # If end_time is missing, use start_time.
    #
    # This keeps event-level persistence analysis
    # operational even when an event has zero observed
    # duration.
    # -----------------------------------------------------
    data["end_time"] = (
        data["end_time"]
        .fillna(
            data["start_time"]
        )
    )

    # -----------------------------------------------------
    # Ensure end_time is never before start_time.
    # -----------------------------------------------------
    invalid_end = (
        data["end_time"]
        < data["start_time"]
    )

    data.loc[
        invalid_end,
        "end_time",
    ] = data.loc[
        invalid_end,
        "start_time",
    ]

    # -----------------------------------------------------
    # Spatial bucket
    # -----------------------------------------------------
    data["location_bucket"] = (
        _build_location_bucket(
            data["mean_latitude"],
            data["mean_longitude"],
            spatial_precision,
        )
    )

    # -----------------------------------------------------
    # Calendar day
    # -----------------------------------------------------
    data["active_date"] = (
        data["start_time"]
        .dt.normalize()
    )

    # -----------------------------------------------------
    # Sort for deterministic processing
    # -----------------------------------------------------
    data = data.sort_values(
        [
            "location_bucket",
            "start_time",
            "event_id",
        ],
        kind="mergesort",
    ).reset_index(
        drop=True
    )

    # -----------------------------------------------------
    # Feature containers
    # -----------------------------------------------------
    feature_rows = []

    # -----------------------------------------------------
    # Process each spatial bucket
    # -----------------------------------------------------
    for location_bucket, group in data.groupby(
        "location_bucket",
        sort=False,
        dropna=False,
    ):

        group = group.reset_index(
            drop=True
        )

        # -------------------------------------------------
        # Missing-coordinate events cannot be linked into
        # a spatial persistent source.
        # -------------------------------------------------
        if pd.isna(
            location_bucket
        ):

            for event_id in group[
                "event_id"
            ]:

                feature_rows.append(
                    {
                        "event_id": event_id,
                        "persistence_observation_count": 1,
                        "persistence_first_seen": np.nan,
                        "persistence_last_seen": np.nan,
                        "persistence_duration_minutes": np.nan,
                        "persistence_duration_days": np.nan,
                        "persistence_location_count": np.nan,
                        "persistence_active_days": np.nan,
                        "persistence_active_day_ratio": np.nan,
                        "persistence_recurrence_rate": np.nan,
                        "persistence_spatial_stability": np.nan,
                        "is_persistent_source": False,
                    }
                )

            continue

        # -------------------------------------------------
        # Source-level statistics
        # -------------------------------------------------
        first_seen = group[
            "start_time"
        ].min()

        last_seen = group[
            "end_time"
        ].max()

        observation_count = len(
            group
        )

        duration = (
            last_seen
            - first_seen
        )

        duration_minutes = (
            duration.total_seconds()
            / 60.0
        )

        duration_days = (
            duration.total_seconds()
            / 86_400.0
        )

        active_days = int(
            group[
                "active_date"
            ].nunique()
        )

        # -------------------------------------------------
# Observed calendar-day span.
#
# The persistence ratio is based on the number of
# calendar dates from first observation to last
# observation, inclusive.
#
# Example:
# Jan 20 19:30 -> Jan 21 07:00
# Calendar span = 2 days
# Active days   = 2
# Ratio         = 1.0
# -------------------------------------------------
        first_calendar_day = first_seen.normalize()
        last_calendar_day = last_seen.normalize()

        observed_calendar_days = (
            last_calendar_day
            - first_calendar_day
        ).days + 1

        active_day_ratio = (
            active_days
            / observed_calendar_days
        )

        active_day_ratio = float(
            np.clip(
                active_day_ratio,
                0.0,
                1.0,
            )
        )

        # -------------------------------------------------
        # Number of unique approximate locations
        # -------------------------------------------------
        location_count = int(
            group[
                "location_bucket"
            ].nunique()
        )

        # -------------------------------------------------
        # Spatial spread
        # -------------------------------------------------
        spatial_stability = (
            _calculate_spatial_stability(
                group
            )
        )

        # -------------------------------------------------
        # Recurrence rate.
        #
        # Number of observations normalized by the
        # observed time span.
        # -------------------------------------------------
        if duration_days > 0:

            recurrence_rate = (
                observation_count
                / duration_days
            )

        else:

            recurrence_rate = float(
                observation_count
            )

        # -------------------------------------------------
        # Persistence decision.
        #
        # This is a deterministic candidate rule.
        # It is NOT an ML probability.
        # -------------------------------------------------
        persistent = (
            observation_count
            >= minimum_observations
            and duration_days
            >= minimum_duration_days
            and active_days
            >= minimum_active_days
            and active_day_ratio
            >= minimum_active_day_ratio
        )

        # Apply spatial criterion only when spatial
        # information is available.
        if (
            persistent
            and np.isfinite(
                spatial_stability
            )
        ):

            max_allowed_spread = (
                spatial_stability_threshold_km
            )

            centroid_latitude = float(
                group[
                    "mean_latitude"
                ].mean()
            )

            centroid_longitude = float(
                group[
                    "mean_longitude"
                ].mean()
            )

            max_distance = 0.0

            for latitude, longitude in zip(
                group[
                    "mean_latitude"
                ].to_numpy(dtype=float),
                group[
                    "mean_longitude"
                ].to_numpy(dtype=float),
            ):

                distance = _haversine_km(
                    latitude,
                    longitude,
                    centroid_latitude,
                    centroid_longitude,
                )

                if np.isfinite(
                    distance
                ):
                    max_distance = max(
                        max_distance,
                        distance,
                    )

            if (
                max_distance
                > max_allowed_spread
            ):
                persistent = False

        # -------------------------------------------------
        # Assign same source-level features to every
        # event belonging to this candidate source.
        # -------------------------------------------------
        for event_id in group[
            "event_id"
        ]:

            feature_rows.append(
                {
                    "event_id": event_id,

                    "persistence_observation_count":
                        observation_count,

                    "persistence_first_seen":
                        first_seen,

                    "persistence_last_seen":
                        last_seen,

                    "persistence_duration_minutes":
                        duration_minutes,

                    "persistence_duration_days":
                        duration_days,

                    "persistence_location_count":
                        location_count,

                    "persistence_active_days":
                        active_days,

                    "persistence_active_day_ratio":
                        active_day_ratio,

                    "persistence_recurrence_rate":
                        recurrence_rate,

                    "persistence_spatial_stability":
                        spatial_stability,

                    "is_persistent_source":
                        bool(persistent),
                }
            )

    # -----------------------------------------------------
    # Convert to dataframe
    # -----------------------------------------------------
    result = pd.DataFrame(
        feature_rows,
        columns=OUTPUT_COLUMNS,
    )

    # -----------------------------------------------------
    # Preserve exact input event coverage/order.
    # -----------------------------------------------------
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
