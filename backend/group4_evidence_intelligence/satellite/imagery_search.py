"""
Satellite imagery search utilities for THERMO-GUARD.

This module provides a provider-independent scene search interface.

It does NOT download imagery.
It works with scene metadata supplied by imagery providers/APIs.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Iterable, List, Optional

import pandas as pd


REQUIRED_SCENE_COLUMNS = {
    "scene_id",
    "source_id",
    "acquisition_time",
    "cloud_cover",
    "latitude",
    "longitude",
}


OUTPUT_COLUMNS = [
    "scene_id",
    "source_id",
    "acquisition_time",
    "cloud_cover",
    "latitude",
    "longitude",
    "days_from_event",
    "spatial_distance_deg",
]


@dataclass(frozen=True)
class SceneMetadata:
    """
    Standardized metadata representation for one satellite scene.
    """

    scene_id: str
    source_id: str
    acquisition_time: datetime
    cloud_cover: float
    latitude: float
    longitude: float


def validate_scene_metadata(
    scenes: pd.DataFrame,
) -> None:
    """
    Validate a satellite scene metadata dataframe.
    """

    if not isinstance(scenes, pd.DataFrame):
        raise TypeError("scenes must be a pandas DataFrame.")

    missing = REQUIRED_SCENE_COLUMNS - set(scenes.columns)

    if missing:
        raise ValueError(
            f"Missing required scene columns: {sorted(missing)}"
        )

    if scenes.empty:
        raise ValueError("Scene metadata dataframe is empty.")

    if scenes["scene_id"].isna().any():
        raise ValueError("scene_id contains missing values.")

    if scenes["source_id"].isna().any():
        raise ValueError("source_id contains missing values.")

    acquisition_time = pd.to_datetime(
        scenes["acquisition_time"],
        errors="coerce",
    )

    if acquisition_time.isna().any():
        raise ValueError(
            "acquisition_time contains invalid timestamps."
        )

    cloud = pd.to_numeric(
        scenes["cloud_cover"],
        errors="coerce",
    )

    if cloud.isna().any():
        raise ValueError(
            "cloud_cover contains invalid values."
        )

    if ((cloud < 0) | (cloud > 100)).any():
        raise ValueError(
            "cloud_cover must be between 0 and 100."
        )

    lat = pd.to_numeric(
        scenes["latitude"],
        errors="coerce",
    )

    lon = pd.to_numeric(
        scenes["longitude"],
        errors="coerce",
    )

    if lat.isna().any() or lon.isna().any():
        raise ValueError(
            "Scene coordinates contain invalid values."
        )

    if ((lat < -90) | (lat > 90)).any():
        raise ValueError(
            "latitude must be between -90 and 90."
        )

    if ((lon < -180) | (lon > 180)).any():
        raise ValueError(
            "longitude must be between -180 and 180."
        )


def standardize_scene_metadata(
    scenes: pd.DataFrame,
) -> pd.DataFrame:
    """
    Standardize scene metadata types and column order.
    """

    validate_scene_metadata(scenes)

    output = scenes.copy()

    output["acquisition_time"] = pd.to_datetime(
        output["acquisition_time"],
        errors="coerce",
    )

    output["cloud_cover"] = pd.to_numeric(
        output["cloud_cover"],
        errors="coerce",
    )

    output["latitude"] = pd.to_numeric(
        output["latitude"],
        errors="coerce",
    )

    output["longitude"] = pd.to_numeric(
        output["longitude"],
        errors="coerce",
    )

    return output


def _spatial_distance_deg(
    event_latitude: float,
    event_longitude: float,
    scene_latitude: pd.Series,
    scene_longitude: pd.Series,
) -> pd.Series:
    """
    Calculate simple coordinate-space distance.

    This is used only for coarse scene filtering.
    It is NOT a ground-distance calculation.
    """

    lat_diff = scene_latitude - event_latitude
    lon_diff = scene_longitude - event_longitude

    return (lat_diff**2 + lon_diff**2) ** 0.5


def search_scenes(
    scenes: pd.DataFrame,
    event_latitude: float,
    event_longitude: float,
    event_time: datetime | str,
    *,
    source_ids: Optional[Iterable[str]] = None,
    max_cloud_cover: float = 80.0,
    time_window_days: int = 7,
    max_spatial_distance_deg: float = 0.5,
) -> pd.DataFrame:
    """
    Search standardized satellite scene metadata around an event.

    Parameters
    ----------
    scenes:
        Scene metadata dataframe.

    event_latitude:
        Thermal event latitude.

    event_longitude:
        Thermal event longitude.

    event_time:
        Thermal event timestamp.

    source_ids:
        Optional list of allowed satellite source IDs.

    max_cloud_cover:
        Maximum acceptable cloud cover percentage.

    time_window_days:
        Number of days before/after event to search.

    max_spatial_distance_deg:
        Coarse coordinate-space search radius.

    Returns
    -------
    pd.DataFrame
        Candidate satellite scenes sorted by temporal proximity.
    """

    scenes = standardize_scene_metadata(scenes)

    event_time = pd.Timestamp(event_time)

    if not -90 <= event_latitude <= 90:
        raise ValueError("event_latitude must be between -90 and 90.")

    if not -180 <= event_longitude <= 180:
        raise ValueError(
            "event_longitude must be between -180 and 180."
        )

    if not 0 <= max_cloud_cover <= 100:
        raise ValueError(
            "max_cloud_cover must be between 0 and 100."
        )

    if time_window_days < 0:
        raise ValueError(
            "time_window_days must be >= 0."
        )

    if max_spatial_distance_deg <= 0:
        raise ValueError(
            "max_spatial_distance_deg must be > 0."
        )

    output = scenes.copy()

    if source_ids is not None:
        source_ids = set(source_ids)

        output = output[
            output["source_id"].isin(source_ids)
        ]

    lower_time = (
        event_time
        - pd.Timedelta(days=time_window_days)
    )

    upper_time = (
        event_time
        + pd.Timedelta(days=time_window_days)
    )

    output = output[
        (output["acquisition_time"] >= lower_time)
        & (output["acquisition_time"] <= upper_time)
    ]

    output = output[
        output["cloud_cover"] <= max_cloud_cover
    ]

    output["spatial_distance_deg"] = _spatial_distance_deg(
        event_latitude,
        event_longitude,
        output["latitude"],
        output["longitude"],
    )

    output = output[
        output["spatial_distance_deg"]
        <= max_spatial_distance_deg
    ]

    output["days_from_event"] = (
        (
            output["acquisition_time"]
            - event_time
        )
        .abs()
        .dt.total_seconds()
        / 86400.0
    )

    output = output[
        OUTPUT_COLUMNS
    ].sort_values(
        ["days_from_event", "cloud_cover"],
        kind="mergesort",
    ).reset_index(drop=True)

    return output


def select_best_scene(
    search_results: pd.DataFrame,
) -> Optional[pd.Series]:
    """
    Select the best candidate scene from search results.

    Ranking:
    1. Temporal proximity
    2. Cloud cover

    Returns None when no scene is available.
    """

    if search_results.empty:
        return None

    required = set(OUTPUT_COLUMNS)

    missing = required - set(search_results.columns)

    if missing:
        raise ValueError(
            f"Missing search result columns: {sorted(missing)}"
        )

    ranked = search_results.sort_values(
        ["days_from_event", "cloud_cover"],
        kind="mergesort",
    )

    return ranked.iloc[0]


def validate_search_output(
    output: pd.DataFrame,
) -> None:
    """
    Validate satellite search output.
    """

    if not isinstance(output, pd.DataFrame):
        raise TypeError("output must be a pandas DataFrame.")

    missing = set(OUTPUT_COLUMNS) - set(output.columns)

    if missing:
        raise ValueError(
            f"Missing output columns: {sorted(missing)}"
        )

    if output.empty:
        print("Satellite imagery search validation: PASS (no matches)")
        return

    if output["scene_id"].isna().any():
        raise ValueError(
            "Search output contains missing scene_id."
        )

    if output["days_from_event"].isna().any():
        raise ValueError(
            "Search output contains missing temporal distance."
        )

    if (
        output["days_from_event"] < 0
    ).any():
        raise ValueError(
            "days_from_event cannot be negative."
        )

    if (
        output["cloud_cover"] < 0
    ).any() or (
        output["cloud_cover"] > 100
    ).any():
        raise ValueError(
            "Invalid cloud-cover values."
        )

    print("Satellite imagery search validation: PASS")