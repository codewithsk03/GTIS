
from __future__ import annotations

from typing import Iterable, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point


WGS84_CRS = "EPSG:4326"


def validate_coordinates(
    latitude: Sequence[float] | np.ndarray | pd.Series,
    longitude: Sequence[float] | np.ndarray | pd.Series,
) -> None:
    """
    Validate latitude and longitude arrays.

    Raises
    ------
    ValueError
        If shapes differ, values are non-finite, or coordinates
        fall outside valid geographic ranges.
    """

    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)

    if lat.shape != lon.shape:
        raise ValueError(
            "Latitude and longitude must have the same shape."
        )

    if not np.isfinite(lat).all():
        raise ValueError(
            "Latitude contains non-finite values."
        )

    if not np.isfinite(lon).all():
        raise ValueError(
            "Longitude contains non-finite values."
        )

    if not ((lat >= -90.0) & (lat <= 90.0)).all():
        raise ValueError(
            "Latitude contains values outside [-90, 90]."
        )

    if not ((lon >= -180.0) & (lon <= 180.0)).all():
        raise ValueError(
            "Longitude contains values outside [-180, 180]."
        )


def create_point(
    latitude: float,
    longitude: float,
) -> Point:
    """
    Create a Shapely Point using latitude/longitude coordinates.

    Shapely uses (x, y) = (longitude, latitude).
    """

    validate_coordinates(
        [latitude],
        [longitude],
    )

    return Point(
        float(longitude),
        float(latitude),
    )


def points_from_coordinates(
    latitude: Sequence[float] | np.ndarray | pd.Series,
    longitude: Sequence[float] | np.ndarray | pd.Series,
) -> list[Point]:
    """
    Create Shapely Point geometries from coordinate arrays.
    """

    validate_coordinates(
        latitude,
        longitude,
    )

    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)

    return [
        Point(float(x), float(y))
        for x, y in zip(lon, lat)
    ]


def dataframe_to_geodataframe(
    dataframe: pd.DataFrame,
    *,
    latitude_column: str = "mean_latitude",
    longitude_column: str = "mean_longitude",
    crs: str = WGS84_CRS,
    geometry_column: str = "geometry",
    drop_invalid: bool = False,
) -> gpd.GeoDataFrame:
    """
    Convert a DataFrame containing latitude/longitude columns
    into a GeoDataFrame.

    Parameters
    ----------
    dataframe:
        Input tabular data.

    latitude_column:
        Name of latitude column.

    longitude_column:
        Name of longitude column.

    crs:
        Coordinate reference system. Defaults to WGS84.

    geometry_column:
        Name of generated geometry column.

    drop_invalid:
        If True, rows with invalid/missing coordinates are removed.
        If False, invalid coordinates become None geometries.
    """

    required = {
        latitude_column,
        longitude_column,
    }

    missing = required - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing coordinate columns: {sorted(missing)}"
        )

    result = dataframe.copy()

    lat = pd.to_numeric(
        result[latitude_column],
        errors="coerce",
    )

    lon = pd.to_numeric(
        result[longitude_column],
        errors="coerce",
    )

    valid = (
        lat.notna()
        & lon.notna()
        & lat.between(-90.0, 90.0)
        & lon.between(-180.0, 180.0)
    )

    if drop_invalid:
        result = result.loc[valid].copy()

        lat = lat.loc[result.index]
        lon = lon.loc[result.index]

        geometries = gpd.points_from_xy(
            lon,
            lat,
        )
    else:
        geometries = gpd.GeoSeries(
            [None] * len(result),
            index=result.index,
            crs=crs,
        )

        if valid.any():
            geometries.loc[valid] = gpd.points_from_xy(
                lon.loc[valid],
                lat.loc[valid],
            )

    return gpd.GeoDataFrame(
        result,
        geometry=geometries,
        crs=crs,
    )


def ensure_wgs84(
    geodataframe: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """
    Return a copy of a GeoDataFrame in WGS84 (EPSG:4326).
    """

    if not isinstance(
        geodataframe,
        gpd.GeoDataFrame,
    ):
        raise TypeError(
            "Input must be a GeoDataFrame."
        )

    result = geodataframe.copy()

    if result.crs is None:
        result = result.set_crs(
            WGS84_CRS,
            allow_override=False,
        )
    elif result.crs.to_string() != WGS84_CRS:
        result = result.to_crs(WGS84_CRS)

    return result


def transform_crs(
    geodataframe: gpd.GeoDataFrame,
    target_crs: str,
) -> gpd.GeoDataFrame:
    """
    Transform a GeoDataFrame to a target CRS.
    """

    if not isinstance(
        geodataframe,
        gpd.GeoDataFrame,
    ):
        raise TypeError(
            "Input must be a GeoDataFrame."
        )

    if not target_crs:
        raise ValueError(
            "target_crs cannot be empty."
        )

    result = geodataframe.copy()

    if result.crs is None:
        result = result.set_crs(
            WGS84_CRS,
            allow_override=False,
        )

    return result.to_crs(target_crs)


def validate_geometries(
    geodataframe: gpd.GeoDataFrame,
) -> dict[str, int]:
    """
    Return basic geometry quality statistics.
    """

    if not isinstance(
        geodataframe,
        gpd.GeoDataFrame,
    ):
        raise TypeError(
            "Input must be a GeoDataFrame."
        )

    geometry = geodataframe.geometry

    missing = int(geometry.isna().sum())

    empty = int(
        geometry.notna()
        & geometry.is_empty
    ).sum()

    valid = int(
        geometry.notna()
        & geometry.is_valid
        & ~geometry.is_empty
    ).sum()

    invalid = int(
        geometry.notna()
        & ~geometry.is_valid
    ).sum()

    return {
        "total": len(geodataframe),
        "missing": missing,
        "empty": empty,
        "valid": valid,
        "invalid": invalid,
    }


def geometry_bounds(
    geodataframe: gpd.GeoDataFrame,
) -> tuple[float, float, float, float]:
    """
    Return total bounds as:

    (min_x, min_y, max_x, max_y)
    """

    if not isinstance(
        geodataframe,
        gpd.GeoDataFrame,
    ):
        raise TypeError(
            "Input must be a GeoDataFrame."
        )

    if geodataframe.empty:
        raise ValueError(
            "Cannot calculate bounds of an empty GeoDataFrame."
        )

    bounds = geodataframe.total_bounds

    if not np.isfinite(bounds).all():
        raise ValueError(
            "Geometry bounds contain non-finite values."
        )

    return tuple(
        float(value)
        for value in bounds
    )
