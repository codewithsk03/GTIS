import pandas as pd
import numpy as np


def calculate_spatial_expansion(candidate_events: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate spatial expansion characteristics for thermal events.

    Spatial expansion is measured from the chronological sequence of
    candidate observations belonging to each event.

    Parameters
    ----------
    candidate_events : pd.DataFrame
        Candidate-level event data containing:
        event_id, time_window, spatial_cell,
        mean_latitude, mean_longitude

    Returns
    -------
    pd.DataFrame
        One row per event containing spatial expansion features.
    """

    required_columns = [
        "event_id",
        "time_window",
        "spatial_cell",
        "mean_latitude",
        "mean_longitude",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in candidate_events.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = candidate_events[required_columns].copy()

    # ---------------------------------------------------------
    # Data type conversion
    # ---------------------------------------------------------

    df["time_window"] = pd.to_datetime(
        df["time_window"],
        errors="coerce"
    )

    df["mean_latitude"] = pd.to_numeric(
        df["mean_latitude"],
        errors="coerce"
    )

    df["mean_longitude"] = pd.to_numeric(
        df["mean_longitude"],
        errors="coerce"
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
            "spatial_cell",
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
        kind="mergesort"
    )

    grouped = df.groupby(
        "event_id",
        sort=False
    )

    # ---------------------------------------------------------
    # Basic spatial sequence features
    # ---------------------------------------------------------

    result = pd.DataFrame(
        index=df["event_id"].drop_duplicates()
    )

    result.index.name = "event_id"

    result["expansion_time_windows"] = (
        grouped["time_window"].nunique()
    )

    result["first_spatial_cell"] = (
        grouped["spatial_cell"].first()
    )

    # ---------------------------------------------------------
    # Spatial cells over the complete event
    # ---------------------------------------------------------

    result["total_unique_spatial_cells"] = (
        grouped["spatial_cell"].nunique()
    )

    # ---------------------------------------------------------
    # First and last spatial positions
    # ---------------------------------------------------------

    result["first_latitude"] = (
        grouped["mean_latitude"].first()
    )

    result["first_longitude"] = (
        grouped["mean_longitude"].first()
    )

    result["last_latitude"] = (
        grouped["mean_latitude"].last()
    )

    result["last_longitude"] = (
        grouped["mean_longitude"].last()
    )

    # ---------------------------------------------------------
    # Latitude / longitude change
    # ---------------------------------------------------------

    result["latitude_shift_deg"] = (
        result["last_latitude"]
        - result["first_latitude"]
    )

    result["longitude_shift_deg"] = (
        result["last_longitude"]
        - result["first_longitude"]
    )

    # ---------------------------------------------------------
    # Approximate geographic shift
    # ---------------------------------------------------------

    latitude_shift_km = (
        result["latitude_shift_deg"].abs() * 111.32
    )

    mean_latitude = (
        result["first_latitude"]
        + result["last_latitude"]
    ) / 2

    longitude_shift_km = (
        result["longitude_shift_deg"].abs()
        * 111.32
        * np.cos(np.radians(mean_latitude))
    )

    result["center_shift_km"] = np.sqrt(
        latitude_shift_km ** 2
        + longitude_shift_km ** 2
    )

    # ---------------------------------------------------------
    # Spatial expansion detection
    # ---------------------------------------------------------

    result["cell_growth"] = (
        result["total_unique_spatial_cells"] - 1
    ).clip(lower=0)

    result["expansion_detected"] = (
        result["total_unique_spatial_cells"] > 1
    )

    # ---------------------------------------------------------
    # Expansion rate
    # ---------------------------------------------------------

    result["expansion_rate_cells_per_window"] = np.where(
        result["expansion_time_windows"] > 1,
        result["cell_growth"]
        / (result["expansion_time_windows"] - 1),
        0.0,
    )

    # ---------------------------------------------------------
    # Expansion category
    # ---------------------------------------------------------

    result["expansion_category"] = np.select(
        [
            result["total_unique_spatial_cells"] == 1,
            result["total_unique_spatial_cells"] <= 3,
            result["total_unique_spatial_cells"] <= 6,
            result["total_unique_spatial_cells"] > 6,
        ],
        [
            "no_expansion",
            "low_expansion",
            "moderate_expansion",
            "high_expansion",
        ],
        default="unknown",
    )

    # ---------------------------------------------------------
    # Reset index
    # ---------------------------------------------------------

    result = result.reset_index()

    return result