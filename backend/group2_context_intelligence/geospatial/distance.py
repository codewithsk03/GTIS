
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


EARTH_RADIUS_KM = 6371.0088


def haversine_distance_km(
    latitude_1: float,
    longitude_1: float,
    latitude_2: float,
    longitude_2: float,
) -> float:
    """
    Calculate great-circle distance between two geographic points.

    Returns
    -------
    float
        Distance in kilometres.
    """

    values = np.asarray(
        [
            latitude_1,
            longitude_1,
            latitude_2,
            longitude_2,
        ],
        dtype=np.float64,
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "All coordinates must be finite numbers."
        )

    if not -90.0 <= latitude_1 <= 90.0:
        raise ValueError("latitude_1 must be between -90 and 90.")

    if not -90.0 <= latitude_2 <= 90.0:
        raise ValueError("latitude_2 must be between -90 and 90.")

    if not -180.0 <= longitude_1 <= 180.0:
        raise ValueError("longitude_1 must be between -180 and 180.")

    if not -180.0 <= longitude_2 <= 180.0:
        raise ValueError("longitude_2 must be between -180 and 180.")

    lat1 = np.radians(latitude_1)
    lat2 = np.radians(latitude_2)

    delta_lat = np.radians(latitude_2 - latitude_1)
    delta_lon = np.radians(longitude_2 - longitude_1)

    a = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2.0) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    c = 2.0 * np.arcsin(np.sqrt(a))

    return float(EARTH_RADIUS_KM * c)


def haversine_distance_array_km(
    latitude_1: Sequence[float] | np.ndarray,
    longitude_1: Sequence[float] | np.ndarray,
    latitude_2: Sequence[float] | np.ndarray,
    longitude_2: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """
    Vectorized element-wise Haversine distance.

    All four inputs must have the same shape.

    Returns
    -------
    numpy.ndarray
        Distances in kilometres.
    """

    lat1 = np.asarray(latitude_1, dtype=np.float64)
    lon1 = np.asarray(longitude_1, dtype=np.float64)
    lat2 = np.asarray(latitude_2, dtype=np.float64)
    lon2 = np.asarray(longitude_2, dtype=np.float64)

    if not (
        lat1.shape
        == lon1.shape
        == lat2.shape
        == lon2.shape
    ):
        raise ValueError(
            "All coordinate arrays must have the same shape."
        )

    if not (
        np.isfinite(lat1).all()
        and np.isfinite(lon1).all()
        and np.isfinite(lat2).all()
        and np.isfinite(lon2).all()
    ):
        raise ValueError(
            "Coordinate arrays must contain only finite values."
        )

    if not ((lat1 >= -90.0) & (lat1 <= 90.0)).all():
        raise ValueError(
            "latitude_1 contains values outside [-90, 90]."
        )

    if not ((lat2 >= -90.0) & (lat2 <= 90.0)).all():
        raise ValueError(
            "latitude_2 contains values outside [-90, 90]."
        )

    if not ((lon1 >= -180.0) & (lon1 <= 180.0)).all():
        raise ValueError(
            "longitude_1 contains values outside [-180, 180]."
        )

    if not ((lon2 >= -180.0) & (lon2 <= 180.0)).all():
        raise ValueError(
            "longitude_2 contains values outside [-180, 180]."
        )

    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)

    delta_lat = np.radians(lat2 - lat1)
    delta_lon = np.radians(lon2 - lon1)

    a = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1_rad)
        * np.cos(lat2_rad)
        * np.sin(delta_lon / 2.0) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    c = 2.0 * np.arcsin(np.sqrt(a))

    return EARTH_RADIUS_KM * c


def add_distance_column(
    events: pd.DataFrame,
    reference_latitude: float,
    reference_longitude: float,
    *,
    latitude_column: str = "mean_latitude",
    longitude_column: str = "mean_longitude",
    output_column: str = "distance_km",
) -> pd.DataFrame:
    """
    Add distance from every event to one reference point.

    The input DataFrame is not modified.
    """

    required = {
        latitude_column,
        longitude_column,
    }

    missing = required - set(events.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    result = events.copy()

    lat = pd.to_numeric(
        result[latitude_column],
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    lon = pd.to_numeric(
        result[longitude_column],
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    valid = (
        np.isfinite(lat)
        & np.isfinite(lon)
        & (lat >= -90.0)
        & (lat <= 90.0)
        & (lon >= -180.0)
        & (lon <= 180.0)
    )

    distances = np.full(
        len(result),
        np.nan,
        dtype=np.float64,
    )

    if valid.any():
        distances[valid] = haversine_distance_array_km(
            lat[valid],
            lon[valid],
            np.full(valid.sum(), reference_latitude),
            np.full(valid.sum(), reference_longitude),
        )

    distances[~valid] = np.nan

    result[output_column] = distances

    return result


def nearest_distance_km(
    event_latitude: float,
    event_longitude: float,
    reference_latitudes: Sequence[float] | np.ndarray,
    reference_longitudes: Sequence[float] | np.ndarray,
) -> float:
    """
    Calculate the distance from one event to the nearest
    reference point.
    """

    refs_lat = np.asarray(
        reference_latitudes,
        dtype=np.float64,
    )

    refs_lon = np.asarray(
        reference_longitudes,
        dtype=np.float64,
    )

    if refs_lat.shape != refs_lon.shape:
        raise ValueError(
            "Reference latitude and longitude arrays "
            "must have the same shape."
        )

    if refs_lat.size == 0:
        return float("nan")

    distances = haversine_distance_array_km(
        np.full(refs_lat.shape, event_latitude),
        np.full(refs_lon.shape, event_longitude),
        refs_lat,
        refs_lon,
    )

    return float(np.min(distances))
