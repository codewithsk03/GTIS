
"""
Industrial Facility Matching
----------------------------
Group 2: Context Intelligence

Purpose
-------
Match thermal events to nearby industrial facilities using spatial
nearest-neighbour operations.

Output includes:
- matched facility_id
- facility distance in kilometres
- whether a facility was found within the configured radius

This module does NOT determine whether the thermal event is an
industrial fire. That decision belongs to Group 3 classification.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import geopandas as gpd


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

EVENT_ID_COLUMN = "event_id"
LATITUDE_COLUMN = "latitude"
LONGITUDE_COLUMN = "longitude"

FACILITY_ID_COLUMN = "facility_id"

DEFAULT_MAX_DISTANCE_KM = 25.0


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_event_columns(
    events: pd.DataFrame,
) -> None:
    """Validate required thermal-event columns."""
    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame.")

    required = {
        EVENT_ID_COLUMN,
        LATITUDE_COLUMN,
        LONGITUDE_COLUMN,
    }

    missing = required - set(events.columns)

    if missing:
        raise ValueError(
            f"Missing required event columns: {sorted(missing)}"
        )


def validate_facility_layer(
    facilities: gpd.GeoDataFrame,
) -> None:
    """Validate the industrial facility GeoDataFrame."""
    if not isinstance(facilities, gpd.GeoDataFrame):
        raise TypeError(
            "facilities must be a GeoDataFrame."
        )

    if FACILITY_ID_COLUMN not in facilities.columns:
        raise ValueError(
            "Facility layer must contain 'facility_id'."
        )

    if facilities.crs is None:
        raise ValueError(
            "Facility layer must have a CRS."
        )

    if facilities.empty:
        raise ValueError(
            "Facility layer is empty."
        )


# ---------------------------------------------------------------------
# Event geometry
# ---------------------------------------------------------------------

def events_to_geodataframe(
    events: pd.DataFrame,
    crs: str = "EPSG:4326",
) -> gpd.GeoDataFrame:
    """
    Convert thermal-event latitude/longitude into a GeoDataFrame.
    """
    validate_event_columns(events)

    out = events.copy()

    out[LATITUDE_COLUMN] = pd.to_numeric(
        out[LATITUDE_COLUMN],
        errors="coerce",
    )

    out[LONGITUDE_COLUMN] = pd.to_numeric(
        out[LONGITUDE_COLUMN],
        errors="coerce",
    )

    valid = (
        out[LATITUDE_COLUMN].notna()
        & out[LONGITUDE_COLUMN].notna()
        & out[LATITUDE_COLUMN].between(-90, 90)
        & out[LONGITUDE_COLUMN].between(-180, 180)
    )

    out = out.loc[valid].copy()

    gdf = gpd.GeoDataFrame(
        out,
        geometry=gpd.points_from_xy(
            out[LONGITUDE_COLUMN],
            out[LATITUDE_COLUMN],
        ),
        crs=crs,
    )

    return gdf.reset_index(drop=True)


# ---------------------------------------------------------------------
# Metric projection
# ---------------------------------------------------------------------

def _project_to_metric(
    gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """
    Project a geographic GeoDataFrame to a metric CRS.

    EPSG:3857 is used as a general-purpose metric CRS for matching.
    Final scientific distance calculations should use an appropriate
    regional projected CRS when higher precision is required.
    """
    if gdf.crs is None:
        raise ValueError("GeoDataFrame must have a CRS.")

    return gdf.to_crs("EPSG:3857")


# ---------------------------------------------------------------------
# Nearest matching
# ---------------------------------------------------------------------

def match_nearest_facility(
    events: gpd.GeoDataFrame,
    facilities: gpd.GeoDataFrame,
    max_distance_km: Optional[float] = DEFAULT_MAX_DISTANCE_KM,
) -> gpd.GeoDataFrame:
    """
    Match each thermal event to its nearest industrial facility.

    Parameters
    ----------
    events:
        Thermal-event GeoDataFrame.
    facilities:
        Industrial facility GeoDataFrame.
    max_distance_km:
        Maximum allowed event-to-facility distance.
        Use None to allow unrestricted nearest matching.

    Returns
    -------
    geopandas.GeoDataFrame

    Notes
    -----
    Every valid event is preserved.

    If no facility is found within max_distance_km:
        facility_id = NaN
        facility_distance_km = NaN
        facility_match = False
    """
    validate_event_columns(events.drop(columns=["geometry"], errors="ignore"))
    validate_facility_layer(facilities)

    if max_distance_km is not None:
        if max_distance_km < 0:
            raise ValueError(
                "max_distance_km cannot be negative."
            )

    events_work = events.copy()

    if not isinstance(events_work, gpd.GeoDataFrame):
        events_work = events_to_geodataframe(events_work)

    if events_work.crs is None:
        raise ValueError(
            "Events GeoDataFrame must have a CRS."
        )

    # Keep original geographic geometry for output.
    original_geometry = events_work.geometry.copy()

    events_metric = _project_to_metric(events_work)
    facilities_metric = _project_to_metric(facilities)

    # sjoin_nearest uses the spatial index instead of a Cartesian
    # event x facility distance matrix.
    joined = gpd.sjoin_nearest(
        events_metric,
        facilities_metric[
            [FACILITY_ID_COLUMN, "geometry"]
        ],
        how="left",
        distance_col="_distance_m",
    )

    # A single event should produce one nearest facility.
    # In the rare case of equidistant facilities, retain the first
    # deterministic match.
    joined = (
        joined
        .reset_index(names="_event_row")
        .sort_values(
            ["_event_row", "_distance_m", FACILITY_ID_COLUMN],
            na_position="last",
        )
        .drop_duplicates(
            subset="_event_row",
            keep="first",
        )
        .sort_values("_event_row")
    )

    result = events_work.iloc[
        joined["_event_row"].to_numpy()
    ].copy()

    result[FACILITY_ID_COLUMN] = (
        joined[FACILITY_ID_COLUMN]
        .to_numpy()
    )

    result["facility_distance_km"] = (
        joined["_distance_m"].to_numpy()
        / 1000.0
    )

    result["facility_match"] = (
        result[FACILITY_ID_COLUMN].notna()
    )

    if max_distance_km is not None:
        outside_radius = (
            result["facility_distance_km"].notna()
            & (
                result["facility_distance_km"]
                > max_distance_km
            )
        )

        result.loc[
            outside_radius,
            FACILITY_ID_COLUMN,
        ] = pd.NA

        result.loc[
            outside_radius,
            "facility_distance_km",
        ] = np.nan

        result.loc[
            outside_radius,
            "facility_match",
        ] = False

    # Preserve the original geographic geometry and CRS.
    result = gpd.GeoDataFrame(
        result,
        geometry=original_geometry.iloc[
            joined["_event_row"].to_numpy()
        ].to_numpy(),
        crs=events_work.crs,
    )

    result = result.drop(
        columns=["_event_row"],
        errors="ignore",
    )

    return result.reset_index(drop=True)


# ---------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------

def detect_and_match_facilities(
    events: pd.DataFrame,
    facilities: gpd.GeoDataFrame,
    max_distance_km: Optional[float] = DEFAULT_MAX_DISTANCE_KM,
) -> gpd.GeoDataFrame:
    """
    Convert event coordinates and perform nearest-facility matching.
    """
    event_gdf = events_to_geodataframe(events)

    return match_nearest_facility(
        event_gdf,
        facilities,
        max_distance_km=max_distance_km,
    )


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def matching_summary(
    matched_events: gpd.GeoDataFrame,
) -> dict:
    """
    Return summary statistics for facility matching.
    """
    if not isinstance(
        matched_events,
        gpd.GeoDataFrame,
    ):
        raise TypeError(
            "matched_events must be a GeoDataFrame."
        )

    if "facility_match" not in matched_events.columns:
        raise ValueError(
            "Missing 'facility_match' column."
        )

    total = len(matched_events)
    matched = int(
        matched_events["facility_match"].sum()
    )

    distances = matched_events.loc[
        matched_events["facility_match"],
        "facility_distance_km",
    ]

    return {
        "event_count": int(total),
        "matched_event_count": matched,
        "unmatched_event_count": int(total - matched),
        "match_rate": (
            float(matched / total)
            if total > 0
            else 0.0
        ),
        "mean_distance_km": (
            float(distances.mean())
            if len(distances) > 0
            else np.nan
        ),
        "median_distance_km": (
            float(distances.median())
            if len(distances) > 0
            else np.nan
        ),
        "max_distance_km": (
            float(distances.max())
            if len(distances) > 0
            else np.nan
        ),
    }
