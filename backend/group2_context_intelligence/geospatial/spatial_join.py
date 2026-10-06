
from __future__ import annotations

from typing import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd


def validate_geodataframes(
    left: gpd.GeoDataFrame,
    right: gpd.GeoDataFrame,
) -> None:
    """Validate GeoDataFrames before spatial operations."""

    if not isinstance(left, gpd.GeoDataFrame):
        raise TypeError(
            "left must be a GeoDataFrame."
        )

    if not isinstance(right, gpd.GeoDataFrame):
        raise TypeError(
            "right must be a GeoDataFrame."
        )

    if left.crs is None:
        raise ValueError(
            "left GeoDataFrame must have a CRS."
        )

    if right.crs is None:
        raise ValueError(
            "right GeoDataFrame must have a CRS."
        )


def spatial_join(
    left: gpd.GeoDataFrame,
    right: gpd.GeoDataFrame,
    *,
    predicate: str = "intersects",
    how: str = "left",
    suffixes: tuple[str, str] = (
        "_left",
        "_right",
    ),
) -> gpd.GeoDataFrame:
    """
    Perform a spatial join between two GeoDataFrames.

    The right layer is automatically transformed to the
    CRS of the left layer.
    """

    validate_geodataframes(left, right)

    if how not in {
        "left",
        "right",
        "inner",
    }:
        raise ValueError(
            "how must be 'left', 'right', or 'inner'."
        )

    right_aligned = right.to_crs(left.crs)

    return gpd.sjoin(
        left,
        right_aligned,
        how=how,
        predicate=predicate,
        lsuffix=suffixes[0].replace("_", ""),
        rsuffix=suffixes[1].replace("_", ""),
    )


def nearest_feature_join(
    events: gpd.GeoDataFrame,
    features: gpd.GeoDataFrame,
    *,
    max_distance_km: float | None = None,
    distance_column: str = "nearest_distance_km",
    feature_id_column: str | None = None,
) -> gpd.GeoDataFrame:
    """
    Match every event to its nearest feature.

    Distance is returned in kilometres.

    A projected CRS is used internally for the nearest
    spatial operation.
    """

    validate_geodataframes(
        events,
        features,
    )

    if max_distance_km is not None:
        max_distance_km = float(
            max_distance_km
        )

        if not np.isfinite(max_distance_km):
            raise ValueError(
                "max_distance_km must be finite."
            )

        if max_distance_km <= 0:
            raise ValueError(
                "max_distance_km must be greater than zero."
            )

    # EPSG:3857 is used here as a generic metric CRS.
    # Production regional analysis can use a more appropriate
    # local projected CRS.
    metric_crs = "EPSG:3857"

    event_metric = events.to_crs(metric_crs)
    feature_metric = features.to_crs(metric_crs)

    feature_columns = list(
        feature_metric.columns
    )

    result = gpd.sjoin_nearest(
        event_metric,
        feature_metric,
        how="left",
        max_distance=(
            None
            if max_distance_km is None
            else max_distance_km * 1000.0
        ),
        distance_col="_distance_m",
        lsuffix="event",
        rsuffix="feature",
    )

    result[distance_column] = (
        result["_distance_m"] / 1000.0
    )

    result = result.drop(
        columns=["_distance_m"],
        errors="ignore",
    )

    # Restore original event CRS.
    result = result.to_crs(events.crs)

    return result


def features_within_radius(
    events: gpd.GeoDataFrame,
    features: gpd.GeoDataFrame,
    radius_km: float,
    *,
    predicate: str = "dwithin",
) -> gpd.GeoDataFrame:
    """
    Return event-feature pairs where features fall within
    the specified radius of events.
    """

    validate_geodataframes(
        events,
        features,
    )

    radius_km = float(radius_km)

    if not np.isfinite(radius_km):
        raise ValueError(
            "radius_km must be finite."
        )

    if radius_km <= 0:
        raise ValueError(
            "radius_km must be greater than zero."
        )

    metric_crs = "EPSG:3857"

    events_metric = events.to_crs(metric_crs)
    features_metric = features.to_crs(metric_crs)

    result = gpd.sjoin(
        events_metric,
        features_metric,
        how="inner",
        predicate=predicate,
        distance=radius_km * 1000.0,
        lsuffix="event",
        rsuffix="feature",
    )

    return result.to_crs(events.crs)


def count_features_within_radius(
    events: gpd.GeoDataFrame,
    features: gpd.GeoDataFrame,
    radius_km: float,
    *,
    output_column: str = "feature_count",
) -> pd.DataFrame:
    """
    Count how many features occur within a radius of each event.

    The output always contains one row per event.
    """

    if "event_id" not in events.columns:
        raise ValueError(
            "events must contain an 'event_id' column."
        )

    pairs = features_within_radius(
        events,
        features,
        radius_km,
    )

    if pairs.empty:
        result = events[
            ["event_id"]
        ].copy()

        result[output_column] = 0

        return result

    event_index_name = events.index.name

    if event_index_name is None:
        event_index_name = "event_index"

    pairs = pairs.reset_index(
        names=event_index_name
    )

    event_id_column = "event_id"

    counts = (
        pairs.groupby(
            event_id_column,
            sort=False,
        )
        .size()
        .rename(output_column)
        .reset_index()
    )

    result = events[
        ["event_id"]
    ].merge(
        counts,
        on="event_id",
        how="left",
    )

    result[output_column] = (
        result[output_column]
        .fillna(0)
        .astype(np.int64)
    )

    return result
