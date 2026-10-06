"""
Industrial Facility Type Intelligence
-------------------------------------

Group 2: Context Intelligence

Purpose
-------
Standardize industrial facility-type labels from different data
sources into a common taxonomy.

This module does not infer facility type from thermal behaviour.
Missing or unsupported source labels are assigned as "unknown".
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

FACILITY_TYPE_COLUMN = "facility_type"

UNKNOWN_TYPE = "unknown"

CANONICAL_TYPES = (
    "power_plant",
    "refinery",
    "steel_plant",
    "cement_plant",
    "mine",
    "gas_facility",
    "lng_terminal",
    "industrial_zone",
    "other",
    "unknown",
)


# ---------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------

TYPE_ALIASES = {
    # Power
    "power plant": "power_plant",
    "powerplant": "power_plant",
    "power station": "power_plant",
    "power_station": "power_plant",
    "thermal power plant": "power_plant",
    "electric power plant": "power_plant",
    "electricity plant": "power_plant",
    "power generation": "power_plant",

    # Refinery
    "refinery": "refinery",
    "oil refinery": "refinery",
    "petroleum refinery": "refinery",
    "crude oil refinery": "refinery",

    # Steel
    "steel plant": "steel_plant",
    "steelplant": "steel_plant",
    "steel mill": "steel_plant",
    "steel works": "steel_plant",
    "iron and steel": "steel_plant",
    "iron & steel": "steel_plant",
    "iron steel": "steel_plant",

    # Cement
    "cement plant": "cement_plant",
    "cementplant": "cement_plant",
    "cement factory": "cement_plant",
    "cement works": "cement_plant",

    # Mining
    "mine": "mine",
    "mining": "mine",
    "mining site": "mine",
    "coal mine": "mine",
    "open pit mine": "mine",
    "open-pit mine": "mine",

    # Gas
    "gas facility": "gas_facility",
    "gas plant": "gas_facility",
    "natural gas facility": "gas_facility",
    "gas processing": "gas_facility",
    "gas processing plant": "gas_facility",

    # LNG
    "lng terminal": "lng_terminal",
    "lng": "lng_terminal",
    "liquefied natural gas": "lng_terminal",
    "liquefied natural gas terminal": "lng_terminal",

    # Industrial zones
    "industrial zone": "industrial_zone",
    "industrial area": "industrial_zone",
    "industrial estate": "industrial_zone",
    "industrial park": "industrial_zone",
    "manufacturing zone": "industrial_zone",

    # Other
    "other": "other",
    "industrial": "other",
}


# ---------------------------------------------------------------------
# Internal normalization helpers
# ---------------------------------------------------------------------

def _normalize_text(value: object) -> str:
    """
    Normalize raw text for comparison.
    """
    if value is None or pd.isna(value):
        return ""

    text = str(value).strip().lower()

    text = (
        text
        .replace("-", " ")
        .replace("_", " ")
        .replace("/", " ")
    )

    return " ".join(text.split())


# Build normalized alias lookup once.
_NORMALIZED_ALIASES = {
    _normalize_text(alias): canonical
    for alias, canonical in TYPE_ALIASES.items()
}


_NORMALIZED_CANONICAL_TYPES = {
    _normalize_text(canonical): canonical
    for canonical in CANONICAL_TYPES
}


# ---------------------------------------------------------------------
# Single-value normalization
# ---------------------------------------------------------------------

def normalize_type_text(
    value: object,
) -> str:
    """
    Convert one raw facility-type value to a canonical type.

    Unknown, empty or unsupported values become "unknown".
    """
    normalized = _normalize_text(value)

    if not normalized:
        return UNKNOWN_TYPE

    if normalized in _NORMALIZED_CANONICAL_TYPES:
        return _NORMALIZED_CANONICAL_TYPES[normalized]

    if normalized in _NORMALIZED_ALIASES:
        return _NORMALIZED_ALIASES[normalized]

    return UNKNOWN_TYPE


# ---------------------------------------------------------------------
# DataFrame normalization
# ---------------------------------------------------------------------

def normalize_facility_types(
    df: pd.DataFrame,
    source_column: str = FACILITY_TYPE_COLUMN,
) -> pd.DataFrame:
    """
    Normalize facility types in a DataFrame.

    The original source value is preserved in
    ``facility_type_raw``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if source_column not in df.columns:
        raise ValueError(
            f"Missing facility type column: {source_column}"
        )

    out = df.copy()

    out["facility_type_raw"] = out[
        source_column
    ].copy()

    out[FACILITY_TYPE_COLUMN] = out[
        source_column
    ].map(normalize_type_text)

    return out


# ---------------------------------------------------------------------
# Boolean type features
# ---------------------------------------------------------------------

def add_facility_type_flags(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add boolean indicators for every canonical facility type.
    """
    if FACILITY_TYPE_COLUMN not in df.columns:
        raise ValueError(
            "Missing standardized facility_type column."
        )

    out = df.copy()

    for facility_type in CANONICAL_TYPES:

        if facility_type == UNKNOWN_TYPE:
            column_name = "is_unknown_facility_type"
        else:
            column_name = f"is_{facility_type}"

        out[column_name] = (
            out[FACILITY_TYPE_COLUMN]
            == facility_type
        )

    return out


# ---------------------------------------------------------------------
# Broad industrial grouping
# ---------------------------------------------------------------------

def add_facility_type_group(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add a broader industrial group.
    """
    if FACILITY_TYPE_COLUMN not in df.columns:
        raise ValueError(
            "Missing standardized facility_type column."
        )

    group_map = {
        "power_plant": "energy",
        "refinery": "energy",
        "steel_plant": "heavy_industry",
        "cement_plant": "heavy_industry",
        "mine": "extraction",
        "gas_facility": "gas",
        "lng_terminal": "gas",
        "industrial_zone": "industrial_zone",
        "other": "other",
        "unknown": "unknown",
    }

    out = df.copy()

    out["facility_type_group"] = (
        out[FACILITY_TYPE_COLUMN]
        .map(group_map)
        .fillna("unknown")
    )

    return out


# ---------------------------------------------------------------------
# Type quality
# ---------------------------------------------------------------------

def add_type_source_quality(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add metadata describing whether a standardized type is known.

    This is a data-quality indicator, not a probability.
    """
    if FACILITY_TYPE_COLUMN not in df.columns:
        raise ValueError(
            "Missing standardized facility_type column."
        )

    out = df.copy()

    out["facility_type_known"] = (
        out[FACILITY_TYPE_COLUMN]
        != UNKNOWN_TYPE
    )

    out["facility_type_quality"] = (
        out["facility_type_known"]
        .map(
            {
                True: "known",
                False: "unknown",
            }
        )
    )

    return out


# ---------------------------------------------------------------------
# Main feature builder
# ---------------------------------------------------------------------

def build_facility_type_features(
    df: pd.DataFrame,
    source_column: str = FACILITY_TYPE_COLUMN,
) -> pd.DataFrame:
    """
    Build the complete facility-type feature set.
    """
    out = normalize_facility_types(
        df,
        source_column=source_column,
    )

    out = add_facility_type_flags(out)

    out = add_facility_type_group(out)

    out = add_type_source_quality(out)

    return out


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def facility_type_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Return facility-type distribution statistics.
    """
    if FACILITY_TYPE_COLUMN not in df.columns:
        raise ValueError(
            "Missing standardized facility_type column."
        )

    counts = (
        df[FACILITY_TYPE_COLUMN]
        .value_counts(dropna=False)
        .to_dict()
    )

    known_count = int(
        (
            df[FACILITY_TYPE_COLUMN]
            != UNKNOWN_TYPE
        ).sum()
    )

    return {
        "facility_count": int(len(df)),
        "known_type_count": known_count,
        "unknown_type_count": int(
            len(df) - known_count
        ),
        "unique_types": int(
            df[FACILITY_TYPE_COLUMN]
            .nunique(dropna=False)
        ),
        "type_distribution": counts,
    }