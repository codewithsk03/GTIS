"""
Thermo-Guard
Group 2 - Context Intelligence
Flare Intelligence

Spatial matching between FIRMS thermal events
and known flare sources.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd


DEFAULT_CRS = "EPSG:4326"
METRIC_CRS = "EPSG:3857"


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def _validate_columns(
    df: pd.DataFrame,
    required: list[str],
    name: str,
) -> None:
    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}"
        )


# ---------------------------------------------------------------------
# Build event GeoDataFrame
# ---------------------------------------------------------------------

def _build_event_gdf(
    events: pd.DataFrame,
    latitude_column: str,
    longitude_column: str,
) -> gpd.GeoDataFrame:

    _validate_columns(
        events,
        [
            latitude_column,
            longitude_column,
        ],
        "events",
    )

    result = events.copy()

    result[latitude_column] = pd.to_numeric(
        result[latitude_column],
        errors="coerce",
    )

    result[longitude_column] = pd.to_numeric(
        result[longitude_column],
        errors="coerce",
    )

    valid = (
        result[latitude_column].between(-90, 90)
        & result[longitude_column].between(-180, 180)
    )

    result = result.loc[valid].copy()

    geometry = gpd.points_from_xy(
        result[longitude_column],
        result[latitude_column],
    )

    return gpd.GeoDataFrame(
        result,
        geometry=geometry,
        crs=DEFAULT_CRS,
    )


# ---------------------------------------------------------------------
# Build flare GeoDataFrame
# ---------------------------------------------------------------------

def _build_flare_gdf(
    flares: pd.DataFrame,
    latitude_column: str,
    longitude_column: str,
) -> gpd.GeoDataFrame:

    _validate_columns(
        flares,
        [
            "flare_id",
            latitude_column,
            longitude_column,
        ],
        "flares",
    )

    result = flares.copy()

    result[latitude_column] = pd.to_numeric(
        result[latitude_column],
        errors="coerce",
    )

    result[longitude_column] = pd.to_numeric(
        result[longitude_column],
        errors="coerce",
    )

    valid = (
        result[latitude_column].between(-90, 90)
        & result[longitude_column].between(-180, 180)
    )

    result = result.loc[valid].copy()

    geometry = gpd.points_from_xy(
        result[longitude_column],
        result[latitude_column],
    )

    return gpd.GeoDataFrame(
        result,
        geometry=geometry,
        crs=DEFAULT_CRS,
    )


# ---------------------------------------------------------------------
# Nearest flare matching
# ---------------------------------------------------------------------

def match_events_to_nearest_flare(
    events: pd.DataFrame,
    flares: pd.DataFrame,
    event_latitude_column: str = "latitude",
    event_longitude_column: str = "longitude",
    flare_latitude_column: str = "latitude",
    flare_longitude_column: str = "longitude",
    max_distance_km: float = 50.0,
) -> pd.DataFrame:
    """
    Match every thermal event to its nearest known flare.

    Events without a flare within max_distance_km remain unmatched.

    Distance is calculated in metres using a projected CRS and
    converted to kilometres.
    """

    if max_distance_km <= 0:
        raise ValueError(
            "max_distance_km must be greater than zero"
        )

    event_gdf = _build_event_gdf(
        events,
        event_latitude_column,
        event_longitude_column,
    )

    flare_gdf = _build_flare_gdf(
        flares,
        flare_latitude_column,
        flare_longitude_column,
    )

    if event_gdf.empty:
        result = events.copy()
        result["flare_id"] = pd.NA
        result["flare_match_distance_km"] = np.nan
        result["flare_match_found"] = False
        return result

    if flare_gdf.empty:
        result = events.copy()
        result["flare_id"] = pd.NA
        result["flare_match_distance_km"] = np.nan
        result["flare_match_found"] = False
        return result

    # -------------------------------------------------------------
    # Project to metric CRS
    # -------------------------------------------------------------

    events_metric = event_gdf.to_crs(METRIC_CRS)
    flares_metric = flare_gdf.to_crs(METRIC_CRS)

    # -------------------------------------------------------------
    # Nearest spatial join
    # -------------------------------------------------------------

    matched = gpd.sjoin_nearest(
        events_metric,
        flares_metric[
            [
                "flare_id",
                "geometry",
            ]
        ],
        how="left",
        distance_col="_flare_distance_m",
        max_distance=max_distance_km * 1000.0,
    )

    matched["flare_match_distance_km"] = (
        matched["_flare_distance_m"] / 1000.0
    )

    matched["flare_match_found"] = (
        matched["flare_id"].notna()
    )

    matched = matched.drop(
        columns=[
            "_flare_distance_m",
            "index_right",
            "geometry",
        ],
        errors="ignore",
    )

    # -------------------------------------------------------------
    # Preserve original event ordering
    # -------------------------------------------------------------

    if "event_id" in events.columns:
        matched = matched.merge(
            events[
                ["event_id"]
            ],
            on="event_id",
            how="right",
            suffixes=("", "_original"),
        )

    return matched


# ---------------------------------------------------------------------
# Attach flare attributes
# ---------------------------------------------------------------------

def attach_flare_attributes(
    matched_events: pd.DataFrame,
    flares: pd.DataFrame,
) -> pd.DataFrame:
    """Attach known-flare metadata to matched events."""

    _validate_columns(
        matched_events,
        ["flare_id"],
        "matched_events",
    )

    _validate_columns(
        flares,
        ["flare_id"],
        "flares",
    )

    flare_attributes = flares.copy()

    attribute_columns = [
        column
        for column in [
            "flare_type",
            "source",
            "is_known_flare",
            "is_gas_flare",
            "is_industrial_flare",
        ]
        if column in flare_attributes.columns
    ]

    flare_attributes = flare_attributes[
        ["flare_id"] + attribute_columns
    ].drop_duplicates(
        subset=["flare_id"]
    )

    result = matched_events.drop(
        columns=attribute_columns,
        errors="ignore",
    ).merge(
        flare_attributes,
        on="flare_id",
        how="left",
    )

    return result


# ---------------------------------------------------------------------
# Complete matching pipeline
# ---------------------------------------------------------------------

def build_flare_matching_features(
    events: pd.DataFrame,
    flares: pd.DataFrame,
    max_distance_km: float = 50.0,
) -> pd.DataFrame:
    """Build complete event-to-flare matching features."""

    result = match_events_to_nearest_flare(
        events,
        flares,
        max_distance_km=max_distance_km,
    )

    result = attach_flare_attributes(
        result,
        flares,
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def flare_matching_summary(
    matched_events: pd.DataFrame,
) -> dict:
    """Return summary statistics for flare matching."""

    _validate_columns(
        matched_events,
        ["flare_match_found"],
        "matched_events",
    )

    found = matched_events[
        "flare_match_found"
    ].fillna(False)

    distance = pd.to_numeric(
        matched_events.get(
            "flare_match_distance_km",
            pd.Series(
                np.nan,
                index=matched_events.index,
            ),
        ),
        errors="coerce",
    )

    return {
        "event_count": int(len(matched_events)),
        "matched_events": int(found.sum()),
        "unmatched_events": int((~found).sum()),
        "match_rate": (
            float(found.mean())
            if len(found) > 0
            else 0.0
        ),
        "mean_match_distance_km": (
            float(distance.mean())
            if distance.notna().any()
            else np.nan
        ),
        "median_match_distance_km": (
            float(distance.median())
            if distance.notna().any()
            else np.nan
        ),
        "max_match_distance_km": (
            float(distance.max())
            if distance.notna().any()
            else np.nan
        ),
    }