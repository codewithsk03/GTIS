import pandas as pd
import numpy as np


def calculate_event_movement(
    candidate_events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate movement and trajectory characteristics of thermal events.

    Movement is estimated from the first and last spatial positions
    observed within each event.

    Parameters
    ----------
    candidate_events : pd.DataFrame
        Candidate-level event data containing:
        event_id, time_window, mean_latitude, mean_longitude

    Returns
    -------
    pd.DataFrame
        One row per event containing movement features.
    """

    # ---------------------------------------------------------
    # Required columns
    # ---------------------------------------------------------

    required_columns = [
        "event_id",
        "time_window",
        "mean_latitude",
        "mean_longitude",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in candidate_events.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # ---------------------------------------------------------
    # Select required columns
    # ---------------------------------------------------------

    df = candidate_events[required_columns].copy()

    # ---------------------------------------------------------
    # Data type conversion
    # ---------------------------------------------------------

    df["time_window"] = pd.to_datetime(
        df["time_window"],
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
    # Remove invalid records
    # ---------------------------------------------------------

    df = df.dropna(
        subset=[
            "event_id",
            "time_window",
            "mean_latitude",
            "mean_longitude",
        ]
    )

    valid_coordinates = (
        df["mean_latitude"].between(-90, 90)
        & df["mean_longitude"].between(-180, 180)
    )

    df = df[valid_coordinates].copy()

    if df.empty:
        raise ValueError(
            "No valid candidate event records available."
        )

    # ---------------------------------------------------------
    # Sort chronologically
    # ---------------------------------------------------------

    df = df.sort_values(
        ["event_id", "time_window"],
        kind="mergesort",
    )

    grouped = df.groupby(
        "event_id",
        sort=False,
    )

    # ---------------------------------------------------------
    # First and last positions
    # ---------------------------------------------------------

    result = pd.DataFrame(
        index=df["event_id"].drop_duplicates()
    )

    result.index.name = "event_id"

    result["start_time"] = (
        grouped["time_window"].first()
    )

    result["end_time"] = (
        grouped["time_window"].last()
    )

    result["start_latitude"] = (
        grouped["mean_latitude"].first()
    )

    result["start_longitude"] = (
        grouped["mean_longitude"].first()
    )

    result["end_latitude"] = (
        grouped["mean_latitude"].last()
    )

    result["end_longitude"] = (
        grouped["mean_longitude"].last()
    )

    # ---------------------------------------------------------
    # Displacement in degrees
    # ---------------------------------------------------------

    result["latitude_displacement_deg"] = (
        result["end_latitude"]
        - result["start_latitude"]
    )

    result["longitude_displacement_deg"] = (
        result["end_longitude"]
        - result["start_longitude"]
    )

    # ---------------------------------------------------------
    # Convert displacement to kilometres
    # ---------------------------------------------------------

    latitude_displacement_km = (
        result["latitude_displacement_deg"].abs()
        * 111.32
    )

    mean_latitude = (
        result["start_latitude"]
        + result["end_latitude"]
    ) / 2

    longitude_displacement_km = (
        result["longitude_displacement_deg"].abs()
        * 111.32
        * np.cos(np.radians(mean_latitude))
    )

    result["north_south_displacement_km"] = (
        latitude_displacement_km
    )

    result["east_west_displacement_km"] = (
        longitude_displacement_km
    )

    result["total_displacement_km"] = np.sqrt(
        latitude_displacement_km ** 2
        + longitude_displacement_km ** 2
    )

    # ---------------------------------------------------------
    # Movement detection
    # ---------------------------------------------------------

    # More than 100 metres is considered detectable movement.
    result["movement_detected"] = (
        result["total_displacement_km"] > 0.1
    )

    # ---------------------------------------------------------
    # Bearing calculation
    # ---------------------------------------------------------

    lat1 = np.radians(
        result["start_latitude"]
    )

    lat2 = np.radians(
        result["end_latitude"]
    )

    delta_lon = np.radians(
        result["end_longitude"]
        - result["start_longitude"]
    )

    x = (
        np.sin(delta_lon)
        * np.cos(lat2)
    )

    y = (
        np.cos(lat1)
        * np.sin(lat2)
        - np.sin(lat1)
        * np.cos(lat2)
        * np.cos(delta_lon)
    )

    bearing = np.degrees(
        np.arctan2(x, y)
    )

    result["movement_bearing_deg"] = (
        bearing + 360
    ) % 360

    # ---------------------------------------------------------
    # Stationary events have no meaningful bearing
    # ---------------------------------------------------------

    result.loc[
        ~result["movement_detected"],
        "movement_bearing_deg",
    ] = np.nan

    # ---------------------------------------------------------
    # Movement direction
    # ---------------------------------------------------------

    def bearing_to_direction(bearing_value):
        if pd.isna(bearing_value):
            return "stationary"

        if (
            337.5 <= bearing_value
            or bearing_value < 22.5
        ):
            return "north"

        elif bearing_value < 67.5:
            return "north_east"

        elif bearing_value < 112.5:
            return "east"

        elif bearing_value < 157.5:
            return "south_east"

        elif bearing_value < 202.5:
            return "south"

        elif bearing_value < 247.5:
            return "south_west"

        elif bearing_value < 292.5:
            return "west"

        else:
            return "north_west"

    result["movement_direction"] = (
        result["movement_bearing_deg"]
        .apply(bearing_to_direction)
    )

    # ---------------------------------------------------------
    # Event duration
    # ---------------------------------------------------------

    duration_hours = (
        (
            result["end_time"]
            - result["start_time"]
        )
        .dt.total_seconds()
        / 3600
    )

    # ---------------------------------------------------------
    # Movement rate
    # ---------------------------------------------------------

    result["movement_rate_km_per_hour"] = np.where(
        duration_hours > 0,
        result["total_displacement_km"]
        / duration_hours,
        0.0,
    )

    # ---------------------------------------------------------
    # Movement category
    # ---------------------------------------------------------

    result["movement_category"] = np.select(
        [
            result["total_displacement_km"] <= 0.1,
            result["total_displacement_km"] <= 1,
            result["total_displacement_km"] <= 5,
            result["total_displacement_km"] > 5,
        ],
        [
            "stationary",
            "low_movement",
            "moderate_movement",
            "high_movement",
        ],
        default="unknown",
    )

    # ---------------------------------------------------------
    # Reset index
    # ---------------------------------------------------------

    result = result.reset_index()

    return result