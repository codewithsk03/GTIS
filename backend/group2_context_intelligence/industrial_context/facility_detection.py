
"""
Industrial Facility Detection
------------------------------
Group 2: Context Intelligence

Purpose
-------
Normalize and validate industrial facility datasets so that downstream
modules can perform facility matching, distance calculation, type/status/
capacity analysis and spatial joins.

This module does NOT:
- classify thermal events
- calculate facility distance
- determine facility type from external knowledge
- assign an event to a facility

Those responsibilities belong to downstream modules.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

REQUIRED_COLUMNS = {
    "facility_id",
    "latitude",
    "longitude",
}

OPTIONAL_COLUMNS = {
    "name",
    "facility_type",
    "status",
    "capacity",
    "source",
}

LATITUDE_MIN = -90.0
LATITUDE_MAX = 90.0
LONGITUDE_MIN = -180.0
LONGITUDE_MAX = 180.0


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_facility_columns(
    df: pd.DataFrame,
    required_columns: Optional[Iterable[str]] = None,
) -> None:
    """
    Validate that a facility DataFrame contains required columns.

    Raises
    ------
    TypeError
        If input is not a pandas DataFrame.
    ValueError
        If required columns are missing.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    required = set(required_columns or REQUIRED_COLUMNS)
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required facility columns: {sorted(missing)}"
        )


# ---------------------------------------------------------------------
# Coordinate cleaning
# ---------------------------------------------------------------------

def clean_facility_coordinates(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert latitude/longitude to numeric values and remove invalid
    coordinate rows.

    Returns
    -------
    pandas.DataFrame
        Cleaned facility records.
    """
    validate_facility_columns(df)

    out = df.copy()

    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")

    valid = (
        out["latitude"].notna()
        & out["longitude"].notna()
        & out["latitude"].between(LATITUDE_MIN, LATITUDE_MAX)
        & out["longitude"].between(LONGITUDE_MIN, LONGITUDE_MAX)
    )

    out = out.loc[valid].copy()

    return out.reset_index(drop=True)


# ---------------------------------------------------------------------
# Facility ID handling
# ---------------------------------------------------------------------

def normalize_facility_ids(
    df: pd.DataFrame,
    prefix: str = "FAC",
) -> pd.DataFrame:
    """
    Ensure every facility has a non-empty unique facility_id.

    Existing valid IDs are preserved.

    Missing IDs receive deterministic generated IDs.
    """
    validate_facility_columns(df)

    out = df.copy()

    ids = out["facility_id"].astype("string").str.strip()

    missing_mask = ids.isna() | ids.eq("")

    generated = [
        f"{prefix}_{i:08d}"
        for i in range(len(out))
    ]

    generated_series = pd.Series(
        generated,
        index=out.index,
        dtype="string",
    )

    ids.loc[missing_mask] = generated_series.loc[missing_mask]

    out["facility_id"] = ids

    # Make duplicate IDs unique while retaining the original ID prefix.
    seen: dict[str, int] = {}
    normalized_ids = []

    for facility_id in out["facility_id"]:
        facility_id = str(facility_id)

        count = seen.get(facility_id, 0)

        if count == 0:
            normalized_ids.append(facility_id)
        else:
            normalized_ids.append(
                f"{facility_id}_{count}"
            )

        seen[facility_id] = count + 1

    out["facility_id"] = normalized_ids

    return out


# ---------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------

def normalize_facility_text(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize optional textual facility fields.

    Empty strings are converted to pandas.NA.
    """
    out = df.copy()

    text_columns = [
        "name",
        "facility_type",
        "status",
        "source",
    ]

    for column in text_columns:
        if column in out.columns:
            values = (
                out[column]
                .astype("string")
                .str.strip()
            )

            values = values.replace("", pd.NA)

            out[column] = values

    return out


# ---------------------------------------------------------------------
# Duplicate handling
# ---------------------------------------------------------------------

def deduplicate_facilities(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Remove exact duplicate facility records.

    Facility IDs are not used as the sole duplicate criterion because
    independent source records may temporarily share IDs.
    """
    validate_facility_columns(df)

    out = df.copy()

    out = out.drop_duplicates(
        subset=[
            "facility_id",
            "latitude",
            "longitude",
        ],
        keep="first",
    )

    return out.reset_index(drop=True)


# ---------------------------------------------------------------------
# Geometry creation
# ---------------------------------------------------------------------

def create_facility_geodataframe(
    df: pd.DataFrame,
    crs: str = "EPSG:4326",
) -> gpd.GeoDataFrame:
    """
    Convert normalized facility coordinates into a GeoDataFrame.

    Geometry is created as Point(longitude, latitude).
    """
    validate_facility_columns(df)

    out = df.copy()

    geometry = [
        Point(float(lon), float(lat))
        for lat, lon in zip(
            out["latitude"],
            out["longitude"],
        )
    ]

    gdf = gpd.GeoDataFrame(
        out,
        geometry=geometry,
        crs=crs,
    )

    return gdf


# ---------------------------------------------------------------------
# Main detection / preparation function
# ---------------------------------------------------------------------

def detect_facilities(
    df: pd.DataFrame,
    prefix: str = "FAC",
    crs: str = "EPSG:4326",
) -> gpd.GeoDataFrame:
    """
    Prepare an industrial facility dataset for Group 2 processing.

    Processing order
    ----------------
    1. Validate schema
    2. Clean coordinates
    3. Normalize facility IDs
    4. Normalize textual attributes
    5. Remove duplicates
    6. Create point geometry
    7. Validate resulting GeoDataFrame

    Returns
    -------
    geopandas.GeoDataFrame
    """
    validate_facility_columns(df)

    out = clean_facility_coordinates(df)

    out = normalize_facility_ids(
        out,
        prefix=prefix,
    )

    out = normalize_facility_text(out)

    out = deduplicate_facilities(out)

    gdf = create_facility_geodataframe(
        out,
        crs=crs,
    )

    if gdf["facility_id"].isna().any():
        raise ValueError(
            "Facility detection produced missing facility IDs."
        )

    if not gdf["facility_id"].is_unique:
        raise ValueError(
            "Facility IDs are not unique after normalization."
        )

    if not gdf.geometry.notna().all():
        raise ValueError(
            "Facility detection produced missing geometries."
        )

    return gdf.reset_index(drop=True)


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def facility_summary(
    gdf: gpd.GeoDataFrame,
) -> dict:
    """
    Return basic facility-layer statistics.
    """
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError(
            "Input must be a GeoDataFrame."
        )

    summary = {
        "facility_count": int(len(gdf)),
        "unique_facility_ids": int(
            gdf["facility_id"].nunique()
        ),
        "geometry_count": int(
            gdf.geometry.notna().sum()
        ),
        "crs": str(gdf.crs),
    }

    if "facility_type" in gdf.columns:
        summary["facility_types"] = int(
            gdf["facility_type"].nunique(
                dropna=True
            )
        )

    if "source" in gdf.columns:
        summary["sources"] = int(
            gdf["source"].nunique(
                dropna=True
            )
        )

    return summary
