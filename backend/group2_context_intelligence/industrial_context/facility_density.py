"""
Industrial Facility Density Intelligence
-----------------------------------------

Group 2: Context Intelligence

Purpose
-------
Calculate the concentration of industrial facilities around thermal
events.

The module uses event-to-facility distances and creates density and
facility-count features for downstream classification.

This module does NOT:
- classify thermal events
- determine fire probability
- determine facility type
- infer missing facilities
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

DISTANCE_COLUMN = "facility_distance_km"

DEFAULT_RADII_KM = (
    1.0,
    5.0,
    10.0,
    25.0,
    50.0,
)


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_density_input(
    df: pd.DataFrame,
) -> None:
    """
    Validate the input DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if DISTANCE_COLUMN not in df.columns:
        raise ValueError(
            "Input must contain 'facility_distance_km'."
        )


# ---------------------------------------------------------------------
# Facility counts
# ---------------------------------------------------------------------

def add_facility_count_within_radius(
    df: pd.DataFrame,
    radius_km: float,
) -> pd.DataFrame:
    """
    Add the number of facility records within a radius.

    The input is expected to contain one row per event-facility
    relationship.

    If facility_id exists, it is used to count actual facilities.
    Otherwise, each valid distance is treated as one facility.
    """
    validate_density_input(df)

    if radius_km <= 0:
        raise ValueError(
            "radius_km must be greater than zero."
        )

    out = df.copy()

    valid = (
        out[DISTANCE_COLUMN].notna()
        & (
            out[DISTANCE_COLUMN] <= radius_km
        )
    )

    if "facility_id" in out.columns:
        out["_facility_within_radius"] = (
            valid
            & out["facility_id"].notna()
        )

    else:
        out["_facility_within_radius"] = valid

    return out


def calculate_facility_counts(
    df: pd.DataFrame,
    event_id_column: str = "event_id",
    radii_km: Iterable[float] = DEFAULT_RADII_KM,
) -> pd.DataFrame:
    """
    Calculate facility counts around each thermal event.

    Returns one row per event.
    """
    validate_density_input(df)

    if event_id_column not in df.columns:
        raise ValueError(
            f"Missing event ID column: {event_id_column}"
        )

    radii = sorted(
        {float(radius) for radius in radii_km}
    )

    if not radii:
        raise ValueError(
            "At least one radius is required."
        )

    if any(radius <= 0 for radius in radii):
        raise ValueError(
            "All radii must be greater than zero."
        )

    working = df.copy()

    working[DISTANCE_COLUMN] = pd.to_numeric(
        working[DISTANCE_COLUMN],
        errors="coerce",
    )

    rows = []

    for event_id, group in working.groupby(
        event_id_column,
        sort=False,
    ):
        distances = group[DISTANCE_COLUMN].dropna()

        if "facility_id" in group.columns:
            valid_facilities = group.loc[
                group[DISTANCE_COLUMN].notna()
                & group["facility_id"].notna(),
                ["facility_id", DISTANCE_COLUMN],
            ].drop_duplicates(
                subset=["facility_id"]
            )

            distances = valid_facilities[
                DISTANCE_COLUMN
            ]

        result = {
            event_id_column: event_id,
        }

        for radius in radii:
            column = (
                "facility_count_within_"
                f"{str(radius).rstrip('0').rstrip('.')}"
                "km"
            )

            result[column] = int(
                (distances <= radius).sum()
            )

        rows.append(result)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Density calculation
# ---------------------------------------------------------------------

def add_facility_density_features(
    counts_df: pd.DataFrame,
    event_id_column: str = "event_id",
    radii_km: Iterable[float] = DEFAULT_RADII_KM,
) -> pd.DataFrame:
    """
    Convert facility counts into facility density per km².

    Density formula:

        facility_count / (pi * radius²)

    The result represents facility records per square kilometre
    within the corresponding circular search area.
    """
    if not isinstance(counts_df, pd.DataFrame):
        raise TypeError(
            "counts_df must be a pandas DataFrame."
        )

    if event_id_column not in counts_df.columns:
        raise ValueError(
            f"Missing event ID column: {event_id_column}"
        )

    radii = sorted(
        {float(radius) for radius in radii_km}
    )

    out = counts_df.copy()

    for radius in radii:
        radius_text = (
            str(radius)
            .rstrip("0")
            .rstrip(".")
        )

        count_column = (
            f"facility_count_within_{radius_text}km"
        )

        density_column = (
            f"facility_density_within_{radius_text}km"
        )

        if count_column not in out.columns:
            raise ValueError(
                f"Missing count column: {count_column}"
            )

        area_km2 = np.pi * (radius ** 2)

        out[density_column] = (
            out[count_column] / area_km2
        )

    return out


# ---------------------------------------------------------------------
# Nearest facility statistics
# ---------------------------------------------------------------------

def add_nearest_facility_features(
    df: pd.DataFrame,
    event_id_column: str = "event_id",
) -> pd.DataFrame:
    """
    Add nearest-facility statistics per event.
    """
    validate_density_input(df)

    if event_id_column not in df.columns:
        raise ValueError(
            f"Missing event ID column: {event_id_column}"
        )

    working = df.copy()

    working[DISTANCE_COLUMN] = pd.to_numeric(
        working[DISTANCE_COLUMN],
        errors="coerce",
    )

    nearest = (
        working.groupby(event_id_column)[
            DISTANCE_COLUMN
        ]
        .min()
        .rename("nearest_facility_distance_km")
    )

    out = pd.DataFrame({
        event_id_column: working[
            event_id_column
        ].drop_duplicates()
    })

    out = out.merge(
        nearest,
        on=event_id_column,
        how="left",
    )

    out["facility_available_nearby"] = (
        out["nearest_facility_distance_km"]
        .notna()
    )

    return out


# ---------------------------------------------------------------------
# Facility concentration category
# ---------------------------------------------------------------------

def add_facility_concentration_category(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Categorize industrial facility concentration.

    Based on number of facilities within 10 km:

        0       isolated
        1       low
        2-4     moderate
        >=5     high
    """
    column = "facility_count_within_10km"

    if column not in df.columns:
        raise ValueError(
            f"Missing column: {column}"
        )

    count = pd.to_numeric(
        df[column],
        errors="coerce",
    )

    conditions = [
        count.isna(),
        count == 0,
        count == 1,
        count < 5,
    ]

    choices = [
        "unknown",
        "isolated",
        "low",
        "moderate",
    ]

    out = df.copy()

    out["facility_concentration_category"] = (
        np.select(
            conditions,
            choices,
            default="high",
        )
    )

    return out


# ---------------------------------------------------------------------
# Main feature builder
# ---------------------------------------------------------------------

def build_facility_density_features(
    df: pd.DataFrame,
    event_id_column: str = "event_id",
    radii_km: Iterable[float] = DEFAULT_RADII_KM,
) -> pd.DataFrame:
    """
    Build the complete facility-density feature set.

    Expected input:
        one or more facility-distance records per event.
    """
    validate_density_input(df)

    counts = calculate_facility_counts(
        df,
        event_id_column=event_id_column,
        radii_km=radii_km,
    )

    density = add_facility_density_features(
        counts,
        event_id_column=event_id_column,
        radii_km=radii_km,
    )

    concentration = add_facility_concentration_category(
        density
    )

    return concentration


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def facility_density_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Return facility-density statistics.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    count_column = "facility_count_within_10km"

    if count_column not in df.columns:
        raise ValueError(
            f"Missing column: {count_column}"
        )

    counts = pd.to_numeric(
        df[count_column],
        errors="coerce",
    )

    return {
        "event_count": int(len(df)),
        "events_with_facility_within_10km": int(
            (counts > 0).sum()
        ),
        "events_without_facility_within_10km": int(
            (counts == 0).sum()
        ),
        "mean_facilities_within_10km": (
            float(counts.mean())
            if counts.notna().any()
            else np.nan
        ),
        "max_facilities_within_10km": (
            int(counts.max())
            if counts.notna().any()
            else 0
        ),
    }