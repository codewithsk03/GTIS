from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ============================================================
# REQUIRED SOURCE COLUMNS
# ============================================================

REQUIRED_SOURCE_COLUMNS = [
    "Country",
    "Latitude",
    "Longitude",
    "Year",
    "Field  Type",
    "Field Name",
    "Field  Operator",
    "Location",
    "Flare Level",
]


# ============================================================
# STANDARDIZED OUTPUT
# ============================================================

OUTPUT_COLUMNS = [
    "flare_id",
    "latitude",
    "longitude",
    "country",
    "first_year",
    "last_year",
    "field_type",
    "field_name",
    "field_operator",
    "location_type",
    "flare_level",
]


# ============================================================
# VALIDATION
# ============================================================

def validate_flare_source_input(
    df: pd.DataFrame,
) -> None:
    """
    Validate the raw flare-source dataframe.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    missing = [
        col
        for col in REQUIRED_SOURCE_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required flare-source columns: {missing}"
        )

    if len(df) == 0:
        raise ValueError(
            "Flare-source dataframe is empty."
        )


def validate_flare_source_output(
    df: pd.DataFrame,
) -> bool:
    """
    Validate standardized flare-source output.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Output must be a pandas DataFrame."
        )

    missing = [
        col
        for col in OUTPUT_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing output columns: {missing}"
        )

    # --------------------------------------------------------
    # flare_id validation
    # --------------------------------------------------------

    if df["flare_id"].isna().any():
        raise ValueError(
            "flare_id contains missing values."
        )

    if df["flare_id"].duplicated().any():
        raise ValueError(
            "flare_id values must be unique."
        )

    # --------------------------------------------------------
    # Coordinate validation
    # --------------------------------------------------------

    if df["latitude"].isna().any():
        raise ValueError(
            "latitude contains missing values."
        )

    if df["longitude"].isna().any():
        raise ValueError(
            "longitude contains missing values."
        )

    if not df["latitude"].between(
        -90,
        90,
    ).all():
        raise ValueError(
            "Invalid latitude values detected."
        )

    if not df["longitude"].between(
        -180,
        180,
    ).all():
        raise ValueError(
            "Invalid longitude values detected."
        )

    if not np.isfinite(
        df["latitude"].to_numpy(
            dtype=float
        )
    ).all():
        raise ValueError(
            "Non-finite latitude values detected."
        )

    if not np.isfinite(
        df["longitude"].to_numpy(
            dtype=float
        )
    ).all():
        raise ValueError(
            "Non-finite longitude values detected."
        )

    # --------------------------------------------------------
    # Expected ID format
    # --------------------------------------------------------

    expected_ids = [
        f"FLARE_{i:06d}"
        for i in range(
            1,
            len(df) + 1,
        )
    ]

    actual_ids = (
        df["flare_id"]
        .astype(str)
        .tolist()
    )

    if actual_ids != expected_ids:
        raise ValueError(
            "flare_id sequence is not canonical. "
            "Expected sequential IDs beginning with "
            "FLARE_000001."
        )

    return True


# ============================================================
# HELPERS
# ============================================================

def _clean_text(
    value,
) -> Optional[str]:
    """
    Normalize a text value.
    """

    if pd.isna(value):
        return None

    value = str(value).strip()

    if not value:
        return None

    return value


def _first_valid(
    series: pd.Series,
) -> Optional[str]:
    """
    Return the first non-null/non-empty value.
    """

    for value in series:
        cleaned = _clean_text(value)

        if cleaned is not None:
            return cleaned

    return None


def _unique_join(
    series: pd.Series,
) -> Optional[str]:
    """
    Combine unique non-empty text values.

    Values are sorted for deterministic output.
    """

    values = []

    for value in series:
        cleaned = _clean_text(value)

        if cleaned is not None:
            values.append(cleaned)

    if not values:
        return None

    return " | ".join(
        sorted(set(values))
    )


def _min_year(
    series: pd.Series,
):
    """
    Return minimum valid year.
    """

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if len(numeric) == 0:
        return pd.NA

    return int(numeric.min())


def _max_year(
    series: pd.Series,
):
    """
    Return maximum valid year.
    """

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if len(numeric) == 0:
        return pd.NA

    return int(numeric.max())


# ============================================================
# RAW DATA LOADER
# ============================================================

def load_flare_source(
    path: str | Path,
    sheet_name: int | str = 0,
) -> pd.DataFrame:
    """
    Load World Bank flare-source data.

    Supported formats:
        .xlsx
        .xls
        .csv
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Flare-source file not found: {path}"
        )

    suffix = path.suffix.lower()

    if suffix in [
        ".xlsx",
        ".xls",
    ]:
        df = pd.read_excel(
            path,
            sheet_name=sheet_name,
        )

    elif suffix == ".csv":
        df = pd.read_csv(
            path
        )

    else:
        raise ValueError(
            "Unsupported file format. "
            "Use .xlsx, .xls or .csv."
        )

    validate_flare_source_input(
        df
    )

    return df


# ============================================================
# COUNTRY FILTER
# ============================================================

def filter_country(
    df: pd.DataFrame,
    country: str = "India",
) -> pd.DataFrame:
    """
    Filter flare-source records by country.
    """

    validate_flare_source_input(
        df
    )

    result = df.copy()

    country_clean = (
        result["Country"]
        .astype("string")
        .str.strip()
        .str.casefold()
    )

    target = (
        country
        .strip()
        .casefold()
    )

    result = result[
        country_clean == target
    ].copy()

    result.reset_index(
        drop=True,
        inplace=True,
    )

    return result


# ============================================================
# COORDINATE CLEANING
# ============================================================

def clean_coordinates(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert coordinates to numeric and remove invalid rows.
    """

    validate_flare_source_input(
        df
    )

    result = df.copy()

    result["Latitude"] = pd.to_numeric(
        result["Latitude"],
        errors="coerce",
    )

    result["Longitude"] = pd.to_numeric(
        result["Longitude"],
        errors="coerce",
    )

    result = result.dropna(
        subset=[
            "Latitude",
            "Longitude",
        ]
    ).copy()

    result = result[
        result["Latitude"].between(
            -90,
            90,
        )
        &
        result["Longitude"].between(
            -180,
            180,
        )
    ].copy()

    result.reset_index(
        drop=True,
        inplace=True,
    )

    return result


# ============================================================
# UNIQUE FLARE LOCATIONS
# ============================================================

def build_unique_flare_sources(
    df: pd.DataFrame,
    coordinate_precision: int = 6,
) -> pd.DataFrame:
    """
    Build canonical unique flare-source locations.

    IMPORTANT
    ---------
    Flare IDs are assigned according to the ORIGINAL
    source-data order after:

        1. coordinate cleaning
        2. coordinate rounding
        3. duplicate-coordinate removal

    Coordinates are NOT sorted.

    This preserves compatibility with the Group 1
    sequential FLARE_000xxx identifiers.

    Example:

        first unique source  -> FLARE_000001
        second unique source -> FLARE_000002
        ...
    """

    validate_flare_source_input(
        df
    )

    # --------------------------------------------------------
    # Clean coordinates
    # --------------------------------------------------------

    cleaned = clean_coordinates(
        df
    )

    if len(cleaned) == 0:
        return pd.DataFrame(
            columns=OUTPUT_COLUMNS
        )

    # --------------------------------------------------------
    # Coordinate keys
    # --------------------------------------------------------

    cleaned["_lat_key"] = (
        cleaned["Latitude"]
        .round(coordinate_precision)
    )

    cleaned["_lon_key"] = (
        cleaned["Longitude"]
        .round(coordinate_precision)
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # Preserve original source order.
    #
    # Do NOT:
    #   - sort coordinates
    #   - hash coordinates
    #   - randomly sample
    #
    # The first occurrence of each coordinate pair
    # determines the canonical flare ID.
    # --------------------------------------------------------

    unique_locations = (
        cleaned[
            [
                "_lat_key",
                "_lon_key",
            ]
        ]
        .drop_duplicates(
            subset=[
                "_lat_key",
                "_lon_key",
            ],
            keep="first",
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Canonical sequential IDs
    # --------------------------------------------------------

    unique_locations["flare_id"] = [
        f"FLARE_{i:06d}"
        for i in range(
            1,
            len(unique_locations) + 1,
        )
    ]

    # --------------------------------------------------------
    # Canonical coordinate table
    # --------------------------------------------------------

    canonical_locations = pd.DataFrame(
        {
            "flare_id": unique_locations[
                "flare_id"
            ],
            "latitude": unique_locations[
                "_lat_key"
            ],
            "longitude": unique_locations[
                "_lon_key"
            ],
        }
    )

    # --------------------------------------------------------
    # Attach canonical ID to EVERY raw record
    #
    # This allows yearly records belonging to the same
    # physical flare location to share one flare_id.
    # --------------------------------------------------------

    cleaned = cleaned.merge(
        canonical_locations,
        left_on=[
            "_lat_key",
            "_lon_key",
        ],
        right_on=[
            "latitude",
            "longitude",
        ],
        how="inner",
        validate="many_to_one",
        sort=False,
    )

    # --------------------------------------------------------
    # Aggregate metadata for each physical flare source
    # --------------------------------------------------------

    metadata = (
        cleaned
        .groupby(
            "flare_id",
            sort=False,
            as_index=False,
        )
        .agg(
            country=(
                "Country",
                _first_valid,
            ),
            first_year=(
                "Year",
                _min_year,
            ),
            last_year=(
                "Year",
                _max_year,
            ),
            field_type=(
                "Field  Type",
                _unique_join,
            ),
            field_name=(
                "Field Name",
                _unique_join,
            ),
            field_operator=(
                "Field  Operator",
                _unique_join,
            ),
            location_type=(
                "Location",
                _unique_join,
            ),
            flare_level=(
                "Flare Level",
                _unique_join,
            ),
        )
    )

    # --------------------------------------------------------
    # Merge metadata onto canonical locations
    # --------------------------------------------------------

    output = canonical_locations.merge(
        metadata,
        on="flare_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    # --------------------------------------------------------
    # Final schema
    # --------------------------------------------------------

    output = output[
        OUTPUT_COLUMNS
    ].copy()

    output.reset_index(
        drop=True,
        inplace=True,
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    validate_flare_source_output(
        output
    )

    return output


# ============================================================
# SOURCE SUMMARY
# ============================================================

def summarize_flare_sources(
    df: pd.DataFrame,
) -> dict:
    """
    Generate basic QA statistics.
    """

    validate_flare_source_output(
        df
    )

    return {
        "total_flare_sources": int(
            len(df)
        ),

        "unique_coordinates": int(
            df[
                [
                    "latitude",
                    "longitude",
                ]
            ]
            .drop_duplicates()
            .shape[0]
        ),

        "countries": int(
            df["country"]
            .dropna()
            .nunique()
        ),

        "field_types": int(
            df["field_type"]
            .dropna()
            .nunique()
        ),

        "operators": int(
            df["field_operator"]
            .dropna()
            .nunique()
        ),

        "missing_field_name": int(
            df["field_name"].isna().sum()
        ),

        "missing_operator": int(
            df["field_operator"].isna().sum()
        ),

        "missing_location_type": int(
            df["location_type"].isna().sum()
        ),

        "missing_flare_level": int(
            df["flare_level"].isna().sum()
        ),

        "multi_year_sources": int(
            (
                df["first_year"]
                !=
                df["last_year"]
            )
            .fillna(False)
            .sum()
        ),
    }


# ============================================================
# END OF MODULE
# ============================================================