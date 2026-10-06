
from __future__ import annotations

import geopandas as gpd
import numpy as np


def validate_buffer_distance(distance_km: float) -> float:
    """
    Validate and normalize a buffer distance in kilometres.
    """

    try:
        distance_km = float(distance_km)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "distance_km must be a positive number."
        ) from exc

    if not np.isfinite(distance_km):
        raise ValueError(
            "distance_km must be finite."
        )

    if distance_km <= 0:
        raise ValueError(
            "distance_km must be greater than zero."
        )

    return distance_km


def create_metric_buffer(
    geodataframe: gpd.GeoDataFrame,
    distance_km: float,
    *,
    metric_crs: str = "EPSG:3857",
    output_geometry_column: str = "geometry",
) -> gpd.GeoDataFrame:
    """
    Create circular buffers around geometries.

    Parameters
    ----------
    geodataframe:
        Input GeoDataFrame.

    distance_km:
        Buffer radius in kilometres.

    metric_crs:
        Projected CRS used for metric buffering.

    output_geometry_column:
        Name of the resulting geometry column.

    Returns
    -------
    GeoDataFrame
        Copy containing buffered geometries.
    """

    if not isinstance(
        geodataframe,
        gpd.GeoDataFrame,
    ):
        raise TypeError(
            "Input must be a GeoDataFrame."
        )

    if geodataframe.crs is None:
        raise ValueError(
            "Input GeoDataFrame must have a CRS."
        )

    distance_km = validate_buffer_distance(
        distance_km
    )

    if geodataframe.empty:
        result = geodataframe.copy()

        result = result.to_crs(metric_crs)

        result[output_geometry_column] = (
            result.geometry.buffer(distance_km * 1000.0)
        )

        result = result.set_geometry(
            output_geometry_column
        )

        return result

    projected = geodataframe.to_crs(metric_crs)

    buffered_geometry = projected.geometry.buffer(
        distance_km * 1000.0
    )

    result = projected.copy()

    result[output_geometry_column] = (
        buffered_geometry
    )

    result = result.set_geometry(
        output_geometry_column
    )

    return result


def create_multiple_buffers(
    geodataframe: gpd.GeoDataFrame,
    distances_km: list[float] | tuple[float, ...],
    *,
    metric_crs: str = "EPSG:3857",
) -> dict[float, gpd.GeoDataFrame]:
    """
    Create multiple independent buffer layers.

    Example
    -------
    {
        1.0: <1 km buffers>,
        5.0: <5 km buffers>,
        10.0: <10 km buffers>
    }
    """

    if not distances_km:
        raise ValueError(
            "distances_km cannot be empty."
        )

    validated_distances = [
        validate_buffer_distance(distance)
        for distance in distances_km
    ]

    if len(set(validated_distances)) != len(
        validated_distances
    ):
        raise ValueError(
            "distances_km contains duplicate distances."
        )

    return {
        distance: create_metric_buffer(
            geodataframe,
            distance,
            metric_crs=metric_crs,
        )
        for distance in validated_distances
    }


def buffer_contains_points(
    buffered_geodataframe: gpd.GeoDataFrame,
    points_geodataframe: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """
    Return point features that fall inside the supplied
    buffered geometries.

    The operation uses a spatial join and preserves the
    point geometry.
    """

    if not isinstance(
        buffered_geodataframe,
        gpd.GeoDataFrame,
    ):
        raise TypeError(
            "buffered_geodataframe must be a GeoDataFrame."
        )

    if not isinstance(
        points_geodataframe,
        gpd.GeoDataFrame,
    ):
        raise TypeError(
            "points_geodataframe must be a GeoDataFrame."
        )

    if (
        buffered_geodataframe.crs is None
        or points_geodataframe.crs is None
    ):
        raise ValueError(
            "Both GeoDataFrames must have a CRS."
        )

    buffers = buffered_geodataframe

    points = points_geodataframe.to_crs(
        buffers.crs
    )

    return gpd.sjoin(
        points,
        buffers,
        how="inner",
        predicate="within",
    )
