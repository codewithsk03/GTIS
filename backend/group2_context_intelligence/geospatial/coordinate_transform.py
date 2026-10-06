"""
Coordinate transformation utilities for Group 2 geospatial processing.

Primary working CRS for stored event coordinates:
    EPSG:4326 (WGS84)

Metric operations should use an appropriate projected CRS.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import geopandas as gpd
import pandas as pd
from pyproj import CRS, Transformer


WGS84_EPSG = 4326


def validate_crs(
    crs: object,
) -> CRS:
    """Validate and return a pyproj CRS object."""

    if crs is None:
        raise ValueError("CRS cannot be None.")

    try:
        return CRS.from_user_input(crs)
    except Exception as exc:
        raise ValueError(
            f"Invalid CRS: {crs}"
        ) from exc


def get_utm_crs(
    latitude: float,
    longitude: float,
) -> CRS:
    """
    Return the UTM CRS appropriate for a coordinate.

    Parameters
    ----------
    latitude : float
        Latitude in degrees.
    longitude : float
        Longitude in degrees.
    """

    if not -90 <= latitude <= 90:
        raise ValueError(
            "latitude must be between -90 and 90."
        )

    if not -180 <= longitude <= 180:
        raise ValueError(
            "longitude must be between -180 and 180."
        )

    zone = int(
        (longitude + 180) // 6
    ) + 1

    zone = max(
        1,
        min(60, zone),
    )

    if latitude >= 0:
        epsg = 32600 + zone
    else:
        epsg = 32700 + zone

    return CRS.from_epsg(epsg)


def transform_coordinates(
    longitude: float,
    latitude: float,
    source_crs: object = "EPSG:4326",
    target_crs: object = "EPSG:3857",
) -> Tuple[float, float]:
    """
    Transform one coordinate pair.

    Returns
    -------
    tuple
        Transformed longitude/x and latitude/y.
    """

    source = validate_crs(source_crs)
    target = validate_crs(target_crs)

    transformer = Transformer.from_crs(
        source,
        target,
        always_xy=True,
    )

    x, y = transformer.transform(
        longitude,
        latitude,
    )

    return float(x), float(y)


def transform_coordinate_arrays(
    longitudes: Iterable[float],
    latitudes: Iterable[float],
    source_crs: object = "EPSG:4326",
    target_crs: object = "EPSG:3857",
) -> Tuple[list[float], list[float]]:
    """Transform arrays of coordinate pairs."""

    source = validate_crs(source_crs)
    target = validate_crs(target_crs)

    transformer = Transformer.from_crs(
        source,
        target,
        always_xy=True,
    )

    x_values, y_values = transformer.transform(
        list(longitudes),
        list(latitudes),
    )

    return (
        [float(value) for value in x_values],
        [float(value) for value in y_values],
    )


def transform_geodataframe(
    gdf: gpd.GeoDataFrame,
    target_crs: object,
    source_crs: Optional[object] = None,
) -> gpd.GeoDataFrame:
    """
    Transform a GeoDataFrame to a target CRS.

    If the GeoDataFrame has no CRS, source_crs must be supplied.
    """

    if not isinstance(
        gdf,
        gpd.GeoDataFrame,
    ):
        raise TypeError(
            "gdf must be a GeoDataFrame."
        )

    target = validate_crs(target_crs)

    result = gdf.copy()

    if result.crs is None:

        if source_crs is None:
            raise ValueError(
                "GeoDataFrame has no CRS. "
                "Provide source_crs."
            )

        source = validate_crs(source_crs)

        result = result.set_crs(
            source,
            allow_override=False,
        )

    elif source_crs is not None:

        source = validate_crs(source_crs)

        if result.crs != source:
            raise ValueError(
                "source_crs does not match "
                "the GeoDataFrame CRS."
            )

    return result.to_crs(target)


def ensure_wgs84(
    gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Return a GeoDataFrame in WGS84."""

    return transform_geodataframe(
        gdf,
        target_crs="EPSG:4326",
    )


def ensure_metric_crs(
    gdf: gpd.GeoDataFrame,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    metric_crs: Optional[object] = None,
) -> gpd.GeoDataFrame:
    """
    Transform a GeoDataFrame into a metric CRS.

    For a local dataset, an appropriate UTM CRS is preferred.
    A user-supplied metric_crs can be used when a specific CRS
    has already been selected for the study region.
    """

    if metric_crs is not None:
        target = validate_crs(metric_crs)

    else:

        if latitude is None or longitude is None:

            if gdf.empty:
                raise ValueError(
                    "latitude and longitude are required "
                    "for an empty GeoDataFrame."
                )

            centroid = gdf.to_crs(
                "EPSG:4326"
            ).geometry.unary_union.centroid

            latitude = float(
                centroid.y
            )

            longitude = float(
                centroid.x
            )

        target = get_utm_crs(
            latitude,
            longitude,
        )

    return transform_geodataframe(
        gdf,
        target_crs=target,
    )


def add_projected_coordinates(
    df: pd.DataFrame,
    latitude_column: str = "latitude",
    longitude_column: str = "longitude",
    target_crs: object = "EPSG:3857",
    x_column: str = "x",
    y_column: str = "y",
) -> pd.DataFrame:
    """
    Add projected x/y coordinates to a regular DataFrame.
    """

    if not isinstance(
        df,
        pd.DataFrame,
    ):
        raise TypeError(
            "df must be a pandas DataFrame."
        )

    required = {
        latitude_column,
        longitude_column,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing coordinate columns: {sorted(missing)}"
        )

    result = df.copy()

    valid = (
        result[latitude_column].notna()
        & result[longitude_column].notna()
    )

    if valid.any():

        x_values, y_values = (
            transform_coordinate_arrays(
                result.loc[
                    valid,
                    longitude_column,
                ],
                result.loc[
                    valid,
                    latitude_column,
                ],
                source_crs="EPSG:4326",
                target_crs=target_crs,
            )
        )

        result.loc[
            valid,
            x_column,
        ] = x_values

        result.loc[
            valid,
            y_column,
        ] = y_values

    result[x_column] = pd.to_numeric(
        result[x_column],
        errors="coerce",
    )

    result[y_column] = pd.to_numeric(
        result[y_column],
        errors="coerce",
    )

    return result


def calculate_metric_distance(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    """Calculate Euclidean distance in CRS units."""

    dx = float(x2) - float(x1)
    dy = float(y2) - float(y1)

    return float(
        (dx * dx + dy * dy) ** 0.5
    )


__all__ = [
    "WGS84_EPSG",
    "validate_crs",
    "get_utm_crs",
    "transform_coordinates",
    "transform_coordinate_arrays",
    "transform_geodataframe",
    "ensure_wgs84",
    "ensure_metric_crs",
    "add_projected_coordinates",
    "calculate_metric_distance",
]