"""
Thermo-Guard
Group 2 - Context Intelligence
Flare Intelligence

World Bank Global Gas Flaring Tracker data preparation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _numeric(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    if column not in df.columns:
        return pd.Series(
            np.nan,
            index=df.index,
            dtype="float64",
        )

    return pd.to_numeric(
        df[column],
        errors="coerce",
    )


def _normalize_text(value) -> str:
    if pd.isna(value):
        return "unknown"

    value = str(value).strip()

    return value if value else "unknown"


# ---------------------------------------------------------------------
# Prepare World Bank flare records
# ---------------------------------------------------------------------

def prepare_worldbank_flares(
    flare_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize World Bank flare records.
    """

    if not isinstance(flare_df, pd.DataFrame):
        raise TypeError(
            "flare_df must be a pandas DataFrame"
        )

    result = flare_df.copy()

    # Common column aliases
    rename_map = {}

    aliases = {
        "lat": "latitude",
        "lon": "longitude",
        "lng": "longitude",
        "country_name": "country",
        "flare_volume": "flaring_volume_mcm",
        "flaring_volume": "flaring_volume_mcm",
        "volume_mcm": "flaring_volume_mcm",
        "gas_volume": "flaring_volume_mcm",
    }

    for source, target in aliases.items():
        if (
            source in result.columns
            and target not in result.columns
        ):
            rename_map[source] = target

    result = result.rename(
        columns=rename_map
    )

    # Required coordinates
    if "latitude" not in result.columns:
        raise ValueError(
            "latitude column is required"
        )

    if "longitude" not in result.columns:
        raise ValueError(
            "longitude column is required"
        )

    result["latitude"] = _numeric(
        result,
        "latitude",
    )

    result["longitude"] = _numeric(
        result,
        "longitude",
    )

    result["coordinates_valid"] = (
        result["latitude"].between(-90, 90)
        & result["longitude"].between(-180, 180)
    )

    result = result.loc[
        result["coordinates_valid"]
    ].copy()

    # -------------------------------------------------------------
    # Identifier
    # -------------------------------------------------------------

    if "flare_id" not in result.columns:
        result["flare_id"] = [
            f"WB_FLARE_{index:08d}"
            for index in range(len(result))
        ]
    else:
        result["flare_id"] = (
            result["flare_id"]
            .astype(str)
            .str.strip()
        )

    result = result.drop_duplicates(
        subset=["flare_id"],
        keep="first",
    )

    # -------------------------------------------------------------
    # Country
    # -------------------------------------------------------------

    if "country" not in result.columns:
        result["country"] = "unknown"
    else:
        result["country"] = (
            result["country"]
            .apply(_normalize_text)
        )

    # -------------------------------------------------------------
    # Flaring volume
    # -------------------------------------------------------------

    if "flaring_volume_mcm" in result.columns:
        result["flaring_volume_mcm"] = _numeric(
            result,
            "flaring_volume_mcm",
        )
    else:
        result["flaring_volume_mcm"] = np.nan

    # -------------------------------------------------------------
    # Year
    # -------------------------------------------------------------

    if "year" in result.columns:
        result["year"] = pd.to_numeric(
            result["year"],
            errors="coerce",
        ).astype("Int64")
    else:
        result["year"] = pd.Series(
            pd.array(
                [pd.NA] * len(result),
                dtype="Int64",
            ),
            index=result.index,
        )

    # -------------------------------------------------------------
    # Source markers
    # -------------------------------------------------------------

    result["source"] = "World Bank"

    result["is_worldbank_flare"] = True

    result["is_gas_flare"] = True

    return result.reset_index(
        drop=True
    )


# ---------------------------------------------------------------------
# Flaring volume features
# ---------------------------------------------------------------------

def calculate_flaring_volume_features(
    flare_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create normalized flaring-volume features.
    """

    result = flare_df.copy()

    volume = _numeric(
        result,
        "flaring_volume_mcm",
    )

    result["flaring_volume_available"] = (
        volume.notna()
    )

    result["flaring_volume_log"] = np.where(
        volume > 0,
        np.log1p(volume),
        np.nan,
    )

    result["flaring_volume_band"] = np.select(
        [
            volume.isna(),
            volume <= 1,
            volume <= 10,
            volume <= 100,
            volume <= 1000,
            volume > 1000,
        ],
        [
            "unknown",
            "very_low",
            "low",
            "moderate",
            "high",
            "very_high",
        ],
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Country / geographic context
# ---------------------------------------------------------------------

def calculate_worldbank_geographic_context(
    flare_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create geographic context indicators."""

    result = flare_df.copy()

    if "country" not in result.columns:
        result["country"] = "unknown"

    result["worldbank_country_available"] = (
        result["country"]
        .astype(str)
        .str.lower()
        .ne("unknown")
    )

    return result


# ---------------------------------------------------------------------
# Flare evidence
# ---------------------------------------------------------------------

def calculate_worldbank_flare_evidence(
    flare_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create World Bank flare-source evidence.

    This indicates presence of an independently catalogued
    gas-flaring source; it is not a fire probability.
    """

    result = flare_df.copy()

    volume = _numeric(
        result,
        "flaring_volume_mcm",
    )

    volume_evidence = np.select(
        [
            volume.isna(),
            volume <= 0,
            volume <= 1,
            volume <= 10,
            volume <= 100,
            volume > 100,
        ],
        [
            0.50,
            0.00,
            0.40,
            0.60,
            0.80,
            1.00,
        ],
        default=0.0,
    )

    source_evidence = (
        result["is_worldbank_flare"]
        .fillna(False)
        .astype(float)
    )

    result["worldbank_flare_evidence"] = (
        0.70 * source_evidence
        + 0.30 * volume_evidence
    ).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Complete builder
# ---------------------------------------------------------------------

def build_worldbank_flare_features(
    flare_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build complete World Bank flare features."""

    result = prepare_worldbank_flares(
        flare_df
    )

    result = calculate_flaring_volume_features(
        result
    )

    result = calculate_worldbank_geographic_context(
        result
    )

    result = calculate_worldbank_flare_evidence(
        result
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def worldbank_flare_summary(
    flare_df: pd.DataFrame,
) -> dict:
    """Return World Bank flare statistics."""

    volume = _numeric(
        flare_df,
        "flaring_volume_mcm",
    )

    return {
        "flare_count": int(len(flare_df)),
        "valid_coordinates": int(
            flare_df["coordinates_valid"].sum()
        )
        if "coordinates_valid"
        in flare_df.columns
        else 0,
        "volume_available": int(
            volume.notna().sum()
        ),
        "mean_flaring_volume_mcm": (
            float(volume.mean())
            if volume.notna().any()
            else np.nan
        ),
        "max_flaring_volume_mcm": (
            float(volume.max())
            if volume.notna().any()
            else np.nan
        ),
        "countries": (
            flare_df["country"]
            .nunique()
            if "country" in flare_df.columns
            else 0
        ),
        "mean_flare_evidence": (
            float(
                flare_df[
                    "worldbank_flare_evidence"
                ].mean()
            )
            if "worldbank_flare_evidence"
            in flare_df.columns
            else np.nan
        ),
    }