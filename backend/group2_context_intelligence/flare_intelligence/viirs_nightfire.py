"""
Thermo-Guard
Group 2 - Context Intelligence
Flare Intelligence

VIIRS Nightfire data preparation and feature extraction.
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


# ---------------------------------------------------------------------
# Normalize Nightfire records
# ---------------------------------------------------------------------

def prepare_viirs_nightfire(
    nightfire_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize VIIRS Nightfire records.
    """

    if not isinstance(nightfire_df, pd.DataFrame):
        raise TypeError(
            "nightfire_df must be a pandas DataFrame"
        )

    result = nightfire_df.copy()

    # Common aliases
    rename_map = {}

    aliases = {
        "lat": "latitude",
        "lon": "longitude",
        "lng": "longitude",
        "temp": "temperature_k",
        "temperature": "temperature_k",
        "frp": "frp_mw",
        "power": "frp_mw",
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

    # Required geographic fields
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

    # Keep valid coordinates
    result = result.loc[
        result["coordinates_valid"]
    ].copy()

    # Thermal fields
    if "temperature_k" in result.columns:
        result["temperature_k"] = _numeric(
            result,
            "temperature_k",
        )

    if "frp_mw" in result.columns:
        result["frp_mw"] = _numeric(
            result,
            "frp_mw",
        )

    # Source marker
    result["nightfire_source"] = (
        "VIIRS_Nightfire"
    )

    result["is_nightfire_record"] = True

    return result.reset_index(
        drop=True
    )


# ---------------------------------------------------------------------
# Thermal intensity features
# ---------------------------------------------------------------------

def calculate_nightfire_intensity(
    nightfire_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create normalized Nightfire intensity features."""

    result = nightfire_df.copy()

    frp = _numeric(
        result,
        "frp_mw",
    )

    temperature = _numeric(
        result,
        "temperature_k",
    )

    result["nightfire_frp_available"] = (
        frp.notna()
    )

    result["nightfire_temperature_available"] = (
        temperature.notna()
    )

    result["nightfire_frp_log"] = np.where(
        frp > 0,
        np.log1p(frp),
        np.nan,
    )

    # Approximate normalized intensity.
    # This is a feature, not a physical probability.
    result["nightfire_intensity_score"] = np.select(
        [
            frp.isna(),
            frp <= 1,
            frp <= 10,
            frp <= 50,
            frp <= 100,
            frp > 100,
        ],
        [
            0.0,
            0.10,
            0.30,
            0.55,
            0.75,
            1.00,
        ],
        default=0.0,
    )

    return result


# ---------------------------------------------------------------------
# Thermal source strength
# ---------------------------------------------------------------------

def classify_nightfire_strength(
    nightfire_df: pd.DataFrame,
) -> pd.DataFrame:
    """Categorize Nightfire thermal source strength."""

    result = nightfire_df.copy()

    frp = _numeric(
        result,
        "frp_mw",
    )

    result["nightfire_strength_category"] = np.select(
        [
            frp.isna(),
            frp <= 1,
            frp <= 10,
            frp <= 50,
            frp <= 100,
            frp > 100,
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
# Nighttime evidence
# ---------------------------------------------------------------------

def calculate_nighttime_evidence(
    nightfire_df: pd.DataFrame,
    day_night_column: str = "daynight",
) -> pd.DataFrame:
    """
    Create nighttime observation evidence when a day/night
    indicator is available.
    """

    result = nightfire_df.copy()

    if day_night_column not in result.columns:
        result["nighttime_observation"] = True
        result["nighttime_evidence"] = 1.0
        return result

    value = (
        result[day_night_column]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    is_night = value.isin(
        [
            "night",
            "n",
            "nighttime",
        ]
    )

    result["nighttime_observation"] = (
        is_night
    )

    result["nighttime_evidence"] = (
        is_night.astype(float)
    )

    return result


# ---------------------------------------------------------------------
# Flare evidence
# ---------------------------------------------------------------------

def calculate_nightfire_flare_evidence(
    nightfire_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine Nightfire-specific evidence.

    This does not classify an event as a flare by itself.
    """

    result = nightfire_df.copy()

    intensity = _numeric(
        result,
        "nightfire_intensity_score",
    ).fillna(0.0)

    nighttime = _numeric(
        result,
        "nighttime_evidence",
    ).fillna(0.0)

    result["nightfire_flare_evidence"] = (
        0.70 * intensity
        + 0.30 * nighttime
    ).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Complete builder
# ---------------------------------------------------------------------

def build_viirs_nightfire_features(
    nightfire_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build complete VIIRS Nightfire features."""

    result = prepare_viirs_nightfire(
        nightfire_df
    )

    result = calculate_nightfire_intensity(
        result
    )

    result = classify_nightfire_strength(
        result
    )

    result = calculate_nighttime_evidence(
        result
    )

    result = calculate_nightfire_flare_evidence(
        result
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def viirs_nightfire_summary(
    nightfire_df: pd.DataFrame,
) -> dict:
    """Return summary statistics."""

    frp = _numeric(
        nightfire_df,
        "frp_mw",
    )

    evidence = _numeric(
        nightfire_df,
        "nightfire_flare_evidence",
    )

    return {
        "record_count": int(len(nightfire_df)),
        "valid_coordinates": int(
            nightfire_df[
                "coordinates_valid"
            ].sum()
        )
        if "coordinates_valid"
        in nightfire_df.columns
        else 0,
        "frp_available": int(
            frp.notna().sum()
        ),
        "temperature_available": int(
            nightfire_df[
                "temperature_k"
            ].notna().sum()
        )
        if "temperature_k"
        in nightfire_df.columns
        else 0,
        "mean_frp_mw": (
            float(frp.mean())
            if frp.notna().any()
            else np.nan
        ),
        "max_frp_mw": (
            float(frp.max())
            if frp.notna().any()
            else np.nan
        ),
        "mean_flare_evidence": (
            float(evidence.mean())
            if evidence.notna().any()
            else np.nan
        ),
    }