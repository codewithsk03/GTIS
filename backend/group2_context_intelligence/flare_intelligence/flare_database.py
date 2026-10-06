"""
Thermo-Guard
Group 2 - Context Intelligence
Flare Intelligence

Known flare-source database utilities.

This module:
- normalizes flare-source records
- validates coordinates and identifiers
- standardizes flare type/source fields
- removes duplicate flare records
- creates GeoDataFrame representations
- provides basic database summary/query helpers

It does NOT perform:
- FIRMS event matching
- flare distance calculation
- routine/anomalous flare classification
- fire-vs-flare differentiation
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import geopandas as gpd


REQUIRED_COLUMNS = [
    "flare_id",
    "latitude",
    "longitude",
]

DEFAULT_CRS = "EPSG:4326"


# ---------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------

def _normalize_text(value) -> Optional[str]:
    """Normalize text values while preserving missing values."""
    if pd.isna(value):
        return None

    value = str(value).strip()

    if not value:
        return None

    return value


def _canonical_flare_type(value) -> str:
    """Map common flare labels to canonical categories."""
    if value is None or pd.isna(value):
        return "unknown"

    text = str(value).strip().lower()

    aliases = {
        "flare": "gas_flare",
        "gas flare": "gas_flare",
        "gas_flare": "gas_flare",
        "flaring": "gas_flare",
        "petroleum flare": "gas_flare",
        "oil flare": "gas_flare",
        "industrial flare": "industrial_flare",
        "industrial": "industrial_flare",
        "refinery flare": "refinery_flare",
        "refinery": "refinery_flare",
        "lng flare": "lng_flare",
        "lng": "lng_flare",
    }

    return aliases.get(text, text if text else "unknown")


def _validate_coordinates(
    df: pd.DataFrame,
    latitude_column: str = "latitude",
    longitude_column: str = "longitude",
) -> pd.Series:
    """Return a boolean mask for valid geographic coordinates."""
    latitude = pd.to_numeric(
        df[latitude_column],
        errors="coerce",
    )

    longitude = pd.to_numeric(
        df[longitude_column],
        errors="coerce",
    )

    return (
        latitude.notna()
        & longitude.notna()
        & latitude.between(-90.0, 90.0)
        & longitude.between(-180.0, 180.0)
    )


# ---------------------------------------------------------------------
# Database preparation
# ---------------------------------------------------------------------

def prepare_flare_database(
    flare_df: pd.DataFrame,
    flare_id_column: str = "flare_id",
    latitude_column: str = "latitude",
    longitude_column: str = "longitude",
    flare_type_column: str = "flare_type",
    source_column: str = "source",
) -> pd.DataFrame:
    """
    Normalize and validate a known flare-source dataset.

    Returns a clean DataFrame with standardized identifiers,
    coordinates, flare type and source information.
    """

    if not isinstance(flare_df, pd.DataFrame):
        raise TypeError("flare_df must be a pandas DataFrame")

    df = flare_df.copy()

    required = [
        flare_id_column,
        latitude_column,
        longitude_column,
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required flare columns: {missing}"
        )

    rename_map = {
        flare_id_column: "flare_id",
        latitude_column: "latitude",
        longitude_column: "longitude",
    }

    if flare_type_column in df.columns:
        rename_map[flare_type_column] = "flare_type"

    if source_column in df.columns:
        rename_map[source_column] = "source"

    df = df.rename(columns=rename_map)

    # -------------------------------------------------------------
    # Identifier normalization
    # -------------------------------------------------------------

    df["flare_id"] = (
        df["flare_id"]
        .astype(str)
        .str.strip()
    )

    invalid_id = (
        df["flare_id"].isin(["", "nan", "None"])
    )

    if invalid_id.any():
        replacement_ids = [
            f"FLARE_{index:08d}"
            for index in df.index[invalid_id]
        ]

        df.loc[invalid_id, "flare_id"] = replacement_ids

    # -------------------------------------------------------------
    # Coordinate normalization
    # -------------------------------------------------------------

    df["latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce",
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce",
    )

    valid_coordinates = _validate_coordinates(
        df,
        "latitude",
        "longitude",
    )

    df["coordinates_valid"] = valid_coordinates

    # Keep valid geographic records only.
    df = df.loc[
        df["coordinates_valid"]
    ].copy()

    # -------------------------------------------------------------
    # Flare type
    # -------------------------------------------------------------

    if "flare_type" not in df.columns:
        df["flare_type"] = "unknown"
    else:
        df["flare_type"] = (
            df["flare_type"]
            .apply(_canonical_flare_type)
        )

    # -------------------------------------------------------------
    # Source
    # -------------------------------------------------------------

    if "source" not in df.columns:
        df["source"] = "unknown"
    else:
        df["source"] = (
            df["source"]
            .apply(_normalize_text)
            .fillna("unknown")
        )

    # -------------------------------------------------------------
    # Duplicate handling
    # -------------------------------------------------------------

    df = df.drop_duplicates(
        subset=["flare_id"],
        keep="first",
    ).reset_index(drop=True)

    # -------------------------------------------------------------
    # Database flags
    # -------------------------------------------------------------

    df["is_known_flare"] = True
    df["is_gas_flare"] = (
        df["flare_type"] == "gas_flare"
    )
    df["is_industrial_flare"] = (
        df["flare_type"].isin(
            [
                "gas_flare",
                "industrial_flare",
                "refinery_flare",
                "lng_flare",
            ]
        )
    )

    return df


# ---------------------------------------------------------------------
# GeoDataFrame construction
# ---------------------------------------------------------------------

def build_flare_geodataframe(
    flare_df: pd.DataFrame,
    crs: str = DEFAULT_CRS,
) -> gpd.GeoDataFrame:
    """
    Convert a prepared flare database into a GeoDataFrame.
    """

    if not isinstance(flare_df, pd.DataFrame):
        raise TypeError("flare_df must be a pandas DataFrame")

    required = [
        "latitude",
        "longitude",
    ]

    missing = [
        column
        for column in required
        if column not in flare_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing coordinate columns: {missing}"
        )

    df = flare_df.copy()

    geometry = gpd.points_from_xy(
        df["longitude"],
        df["latitude"],
    )

    return gpd.GeoDataFrame(
        df,
        geometry=geometry,
        crs=crs,
    )


# ---------------------------------------------------------------------
# Database query helpers
# ---------------------------------------------------------------------

def filter_flare_types(
    flare_df: pd.DataFrame,
    flare_types: Sequence[str],
) -> pd.DataFrame:
    """Return flare records belonging to requested flare types."""

    if "flare_type" not in flare_df.columns:
        raise ValueError(
            "flare_type column is required"
        )

    normalized_types = {
        _canonical_flare_type(value)
        for value in flare_types
    }

    return flare_df.loc[
        flare_df["flare_type"].isin(normalized_types)
    ].copy()


def filter_flare_source(
    flare_df: pd.DataFrame,
    source: str,
) -> pd.DataFrame:
    """Return flare records from a specific source."""

    if "source" not in flare_df.columns:
        raise ValueError(
            "source column is required"
        )

    normalized_source = _normalize_text(source)

    return flare_df.loc[
        flare_df["source"] == normalized_source
    ].copy()


def get_flare_by_id(
    flare_df: pd.DataFrame,
    flare_id: str,
) -> pd.DataFrame:
    """Retrieve a flare record by flare identifier."""

    if "flare_id" not in flare_df.columns:
        raise ValueError(
            "flare_id column is required"
        )

    return flare_df.loc[
        flare_df["flare_id"].astype(str)
        == str(flare_id)
    ].copy()


# ---------------------------------------------------------------------
# Database summary
# ---------------------------------------------------------------------

def flare_database_summary(
    flare_df: pd.DataFrame,
) -> dict:
    """Return high-level statistics for the flare database."""

    if not isinstance(flare_df, pd.DataFrame):
        raise TypeError("flare_df must be a pandas DataFrame")

    summary = {
        "flare_count": int(len(flare_df)),
        "unique_flare_ids": (
            int(flare_df["flare_id"].nunique())
            if "flare_id" in flare_df.columns
            else 0
        ),
        "valid_coordinate_records": (
            int(flare_df["coordinates_valid"].sum())
            if "coordinates_valid" in flare_df.columns
            else 0
        ),
        "industrial_flare_records": (
            int(flare_df["is_industrial_flare"].sum())
            if "is_industrial_flare" in flare_df.columns
            else 0
        ),
        "gas_flare_records": (
            int(flare_df["is_gas_flare"].sum())
            if "is_gas_flare" in flare_df.columns
            else 0
        ),
        "flare_types": (
            flare_df["flare_type"]
            .value_counts()
            .to_dict()
            if "flare_type" in flare_df.columns
            else {}
        ),
        "sources": (
            flare_df["source"]
            .value_counts()
            .to_dict()
            if "source" in flare_df.columns
            else {}
        ),
    }

    return summary