
"""
Industrial Facility Distance Features
--------------------------------------
Group 2: Context Intelligence

Purpose
-------
Generate facility-proximity features for thermal events.

This module does NOT:
- classify an event as an industrial fire
- determine facility type
- determine facility operational status
- calculate fire probability

It only converts event-to-facility distance into useful
proximity features for downstream intelligence/classification.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


DISTANCE_COLUMN = "facility_distance_km"

DEFAULT_DISTANCE_BANDS_KM = (
    1.0,
    5.0,
    10.0,
    25.0,
    50.0,
)


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_distance_input(
    df: pd.DataFrame,
) -> None:
    """Validate required facility-distance input."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if DISTANCE_COLUMN not in df.columns:
        raise ValueError(
            "Input must contain 'facility_distance_km'."
        )


# ---------------------------------------------------------------------
# Distance normalization
# ---------------------------------------------------------------------

def normalize_distance(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert facility distance to numeric kilometres.

    Negative distances are treated as invalid and converted to NaN.
    """
    validate_distance_input(df)

    out = df.copy()

    out[DISTANCE_COLUMN] = pd.to_numeric(
        out[DISTANCE_COLUMN],
        errors="coerce",
    )

    out.loc[
        out[DISTANCE_COLUMN] < 0,
        DISTANCE_COLUMN,
    ] = np.nan

    return out


# ---------------------------------------------------------------------
# Distance in metres
# ---------------------------------------------------------------------

def add_distance_meters(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Add facility distance in metres."""
    out = normalize_distance(df)

    out["facility_distance_m"] = (
        out[DISTANCE_COLUMN] * 1000.0
    )

    return out


# ---------------------------------------------------------------------
# Proximity score
# ---------------------------------------------------------------------

def add_proximity_score(
    df: pd.DataFrame,
    scale_km: float = 25.0,
) -> pd.DataFrame:
    """
    Add a normalized proximity score in [0, 1].

    Formula:
        exp(-distance / scale)

    Therefore:
        distance = 0 km  -> 1.0
        larger distance  -> progressively smaller score

    Missing/unmatched facilities receive 0.
    """
    if scale_km <= 0:
        raise ValueError(
            "scale_km must be greater than zero."
        )

    out = normalize_distance(df)

    distance = out[DISTANCE_COLUMN]

    out["facility_proximity_score"] = np.where(
        distance.notna(),
        np.exp(-distance / scale_km),
        0.0,
    )

    out["facility_proximity_score"] = np.clip(
        out["facility_proximity_score"],
        0.0,
        1.0,
    )

    return out


# ---------------------------------------------------------------------
# Distance bands
# ---------------------------------------------------------------------

def add_distance_bands(
    df: pd.DataFrame,
    bands_km: Iterable[float] = DEFAULT_DISTANCE_BANDS_KM,
) -> pd.DataFrame:
    """
    Add boolean proximity indicators for configured distance bands.

    Example:
        within_5km = distance <= 5 km
    """
    out = normalize_distance(df)

    bands = sorted(
        {
            float(band)
            for band in bands_km
        }
    )

    if not bands:
        raise ValueError(
            "At least one distance band is required."
        )

    if any(band <= 0 for band in bands):
        raise ValueError(
            "Distance bands must be greater than zero."
        )

    for band in bands:
        column_name = (
            f"within_{str(band).rstrip('0').rstrip('.')}"
            f"km"
        )

        out[column_name] = (
            out[DISTANCE_COLUMN].notna()
            & (
                out[DISTANCE_COLUMN] <= band
            )
        )

    return out


# ---------------------------------------------------------------------
# Distance category
# ---------------------------------------------------------------------

def add_distance_category(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Categorize facility proximity.

    Categories:
        immediate  <= 1 km
        near       <= 5 km
        moderate   <= 10 km
        distant    <= 25 km
        remote     > 25 km
        unmatched  no facility
    """
    out = normalize_distance(df)

    distance = out[DISTANCE_COLUMN]

    conditions = [
        distance.isna(),
        distance <= 1.0,
        distance <= 5.0,
        distance <= 10.0,
        distance <= 25.0,
    ]

    choices = [
        "unmatched",
        "immediate",
        "near",
        "moderate",
        "distant",
    ]

    out["facility_distance_category"] = np.select(
        conditions,
        choices,
        default="remote",
    )

    return out


# ---------------------------------------------------------------------
# Main feature builder
# ---------------------------------------------------------------------

def build_facility_distance_features(
    df: pd.DataFrame,
    proximity_scale_km: float = 25.0,
    bands_km: Iterable[float] = DEFAULT_DISTANCE_BANDS_KM,
) -> pd.DataFrame:
    """
    Build the complete facility-distance feature set.
    """
    out = normalize_distance(df)

    out = add_distance_meters(out)

    out = add_proximity_score(
        out,
        scale_km=proximity_scale_km,
    )

    out = add_distance_bands(
        out,
        bands_km=bands_km,
    )

    out = add_distance_category(out)

    return out


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def facility_distance_summary(
    df: pd.DataFrame,
) -> dict:
    """Return summary statistics for facility distance."""
    validate_distance_input(df)

    distance = pd.to_numeric(
        df[DISTANCE_COLUMN],
        errors="coerce",
    )

    valid = distance.dropna()

    return {
        "event_count": int(len(df)),
        "matched_event_count": int(valid.size),
        "unmatched_event_count": int(
            distance.isna().sum()
        ),
        "mean_distance_km": (
            float(valid.mean())
            if len(valid)
            else np.nan
        ),
        "median_distance_km": (
            float(valid.median())
            if len(valid)
            else np.nan
        ),
        "min_distance_km": (
            float(valid.min())
            if len(valid)
            else np.nan
        ),
        "max_distance_km": (
            float(valid.max())
            if len(valid)
            else np.nan
        ),
    }
