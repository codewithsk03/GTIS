import pandas as pd
import numpy as np


def calculate_spatial_extent(
    candidate_events: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate spatial extent metrics for each thermal event.

    Uses event-linked candidate positions to estimate the
    geographic footprint of each event.

    Returns one record per event.
    """

    required_columns = [
        "event_id",
        "mean_latitude",
        "mean_longitude",
        "spatial_cell",
    ]

    missing = [
        column
        for column in required_columns
        if column not in candidate_events.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = candidate_events[
        required_columns
    ].copy()

    # Numeric conversion
    df["mean_latitude"] = pd.to_numeric(
        df["mean_latitude"],
        errors="coerce"
    )

    df["mean_longitude"] = pd.to_numeric(
        df["mean_longitude"],
        errors="coerce"
    )

    # Remove invalid coordinates
    df = df.dropna(
        subset=[
            "event_id",
            "mean_latitude",
            "mean_longitude",
        ]
    )

    valid_coordinates = (
        df["mean_latitude"].between(-90, 90)
        & df["mean_longitude"].between(-180, 180)
    )

    df = df[valid_coordinates]

    if df.empty:
        raise ValueError(
            "No valid event coordinates available."
        )

    # Event-level spatial bounds
    grouped = df.groupby(
        "event_id",
        sort=False
    )

    result = grouped.agg(
        spatial_cell_count=(
            "spatial_cell",
            "nunique"
        ),
        min_latitude=(
            "mean_latitude",
            "min"
        ),
        max_latitude=(
            "mean_latitude",
            "max"
        ),
        min_longitude=(
            "mean_longitude",
            "min"
        ),
        max_longitude=(
            "mean_longitude",
            "max"
        ),
        centroid_latitude=(
            "mean_latitude",
            "mean"
        ),
        centroid_longitude=(
            "mean_longitude",
            "mean"
        ),
    ).reset_index()

    # Latitude / longitude span
    result["latitude_span"] = (
        result["max_latitude"]
        - result["min_latitude"]
    )

    result["longitude_span"] = (
        result["max_longitude"]
        - result["min_longitude"]
    )

    # Approximate conversion from degrees to kilometres.
    # Latitude: approximately 111.32 km per degree.
    result["latitude_extent_km"] = (
        result["latitude_span"] * 111.32
    )

    # Longitude distance depends on latitude.
    result["longitude_extent_km"] = (
        result["longitude_span"]
        * 111.32
        * np.cos(
            np.radians(
                result["centroid_latitude"]
            )
        )
    )

    # Bounding-box diagonal
    result["spatial_diameter_km"] = np.sqrt(
        result["latitude_extent_km"] ** 2
        + result["longitude_extent_km"] ** 2
    )

    # Approximate bounding-box footprint
    result["spatial_footprint_km2"] = (
        result["latitude_extent_km"]
        * result["longitude_extent_km"]
    )

    # Single-cell / multi-cell classification
    result["spatial_extent_category"] = np.select(
        [
            result["spatial_cell_count"] == 1,
            result["spatial_cell_count"] > 1,
        ],
        [
            "localized",
            "expanded",
        ],
        default="unknown",
    )

    return result