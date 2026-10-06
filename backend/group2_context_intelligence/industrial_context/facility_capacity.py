"""
Industrial Facility Capacity Intelligence
------------------------------------------

Group 2: Context Intelligence

Purpose
-------
Normalize facility capacity values and create capacity-related
features for downstream industrial-context analysis.

Supported capacity units:
- MW
- GW
- ktpa
- mtpa
- tonnes/year
- barrels/day
- bpd

This module does not estimate missing capacity values.
Missing or unsupported capacity values remain NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

CAPACITY_COLUMN = "capacity"

CAPACITY_VALUE_COLUMN = "capacity_value"

CAPACITY_UNIT_COLUMN = "capacity_unit"

NORMALIZED_CAPACITY_MW = "capacity_mw"

NORMALIZED_CAPACITY_TPY = "capacity_tonnes_per_year"

NORMALIZED_CAPACITY_BPD = "capacity_barrels_per_day"


# ---------------------------------------------------------------------
# Unit normalization
# ---------------------------------------------------------------------

def normalize_capacity_unit(
    value: object,
) -> str | None:
    """
    Normalize a capacity unit to a canonical unit.

    Returns
    -------
    str | None
        Canonical unit or None when unsupported/missing.
    """
    if value is None or pd.isna(value):
        return None

    text = str(value).strip().lower()

    text = (
        text
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
        .replace("/", "")
    )

    unit_map = {
        # Power
        "mw": "MW",
        "megawatt": "MW",
        "megawatts": "MW",

        "gw": "GW",
        "gigawatt": "GW",
        "gigawatts": "GW",

        # Mass/year
        "ktpa": "ktpa",
        "ktpy": "ktpa",
        "kilotonneperyear": "ktpa",
        "kilotonnesperyear": "ktpa",

        "mtpa": "mtpa",
        "mtpy": "mtpa",
        "milliontonnesperyear": "mtpa",
        "milliontonneperyear": "mtpa",

        "tonnesyear": "tonnes/year",
        "tonneyear": "tonnes/year",
        "tonsyear": "tonnes/year",
        "tonnesperyear": "tonnes/year",
        "tonsperyear": "tonnes/year",

        # Oil
        "bpd": "bpd",
        "barrelsday": "bpd",
        "barrelsperday": "bpd",
    }

    return unit_map.get(text)


# ---------------------------------------------------------------------
# Capacity parsing
# ---------------------------------------------------------------------

def parse_capacity(
    value: object,
) -> tuple[float, str | None]:
    """
    Parse a capacity value that may contain both number and unit.

    Examples
    --------
    1200 MW
    2.5 GW
    10 Mtpa
    50000 bpd
    """
    if value is None or pd.isna(value):
        return np.nan, None

    if isinstance(value, (int, float, np.number)):
        if np.isfinite(value):
            return float(value), None

        return np.nan, None

    text = str(value).strip()

    if not text:
        return np.nan, None

    # Extract numeric portion.
    import re

    match = re.search(
        r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)",
        text,
    )

    if match is None:
        return np.nan, None

    number = float(match.group())

    unit_text = text[match.end():].strip()

    unit = normalize_capacity_unit(
        unit_text
    )

    if unit is None:
        return number, None

    return number, unit


# ---------------------------------------------------------------------
# DataFrame capacity extraction
# ---------------------------------------------------------------------

def extract_capacity_components(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Extract numeric capacity value and normalized capacity unit.

    The original capacity column is preserved.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if CAPACITY_COLUMN not in df.columns:
        raise ValueError(
            f"Missing capacity column: {CAPACITY_COLUMN}"
        )

    out = df.copy()

    parsed = out[CAPACITY_COLUMN].map(
        parse_capacity
    )

    out[CAPACITY_VALUE_COLUMN] = [
        item[0] for item in parsed
    ]

    out[CAPACITY_UNIT_COLUMN] = [
        item[1] for item in parsed
    ]

    return out


# ---------------------------------------------------------------------
# Power capacity normalization
# ---------------------------------------------------------------------

def add_capacity_mw(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize MW/GW capacity values to MW.

    Non-power units remain NaN.
    """
    required = {
        CAPACITY_VALUE_COLUMN,
        CAPACITY_UNIT_COLUMN,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing capacity components: {sorted(missing)}"
        )

    out = df.copy()

    values = pd.to_numeric(
        out[CAPACITY_VALUE_COLUMN],
        errors="coerce",
    )

    units = out[CAPACITY_UNIT_COLUMN]

    out[NORMALIZED_CAPACITY_MW] = np.nan

    mw_mask = units.eq("MW")
    gw_mask = units.eq("GW")

    out.loc[
        mw_mask,
        NORMALIZED_CAPACITY_MW,
    ] = values.loc[mw_mask]

    out.loc[
        gw_mask,
        NORMALIZED_CAPACITY_MW,
    ] = values.loc[gw_mask] * 1000.0

    return out


# ---------------------------------------------------------------------
# Production capacity normalization
# ---------------------------------------------------------------------

def add_capacity_tonnes_per_year(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize ktpa, mtpa and tonnes/year to tonnes/year.

    Non-production capacity units remain NaN.
    """
    required = {
        CAPACITY_VALUE_COLUMN,
        CAPACITY_UNIT_COLUMN,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing capacity components: {sorted(missing)}"
        )

    out = df.copy()

    values = pd.to_numeric(
        out[CAPACITY_VALUE_COLUMN],
        errors="coerce",
    )

    units = out[CAPACITY_UNIT_COLUMN]

    out[NORMALIZED_CAPACITY_TPY] = np.nan

    ktpa_mask = units.eq("ktpa")
    mtpa_mask = units.eq("mtpa")
    tpy_mask = units.eq("tonnes/year")

    out.loc[
        ktpa_mask,
        NORMALIZED_CAPACITY_TPY,
    ] = values.loc[ktpa_mask] * 1_000.0

    out.loc[
        mtpa_mask,
        NORMALIZED_CAPACITY_TPY,
    ] = values.loc[mtpa_mask] * 1_000_000.0

    out.loc[
        tpy_mask,
        NORMALIZED_CAPACITY_TPY,
    ] = values.loc[tpy_mask]

    return out


# ---------------------------------------------------------------------
# Oil capacity normalization
# ---------------------------------------------------------------------

def add_capacity_bpd(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize oil-related capacity to barrels/day.
    """
    required = {
        CAPACITY_VALUE_COLUMN,
        CAPACITY_UNIT_COLUMN,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing capacity components: {sorted(missing)}"
        )

    out = df.copy()

    values = pd.to_numeric(
        out[CAPACITY_VALUE_COLUMN],
        errors="coerce",
    )

    units = out[CAPACITY_UNIT_COLUMN]

    out[NORMALIZED_CAPACITY_BPD] = np.nan

    bpd_mask = units.eq("bpd")

    out.loc[
        bpd_mask,
        NORMALIZED_CAPACITY_BPD,
    ] = values.loc[bpd_mask]

    return out


# ---------------------------------------------------------------------
# Capacity availability
# ---------------------------------------------------------------------

def add_capacity_availability(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add capacity availability indicators.

    This is a data-quality feature, not an estimated value.
    """
    out = df.copy()

    normalized_columns = [
        NORMALIZED_CAPACITY_MW,
        NORMALIZED_CAPACITY_TPY,
        NORMALIZED_CAPACITY_BPD,
    ]

    available = pd.Series(
        False,
        index=out.index,
    )

    for column in normalized_columns:
        if column in out.columns:
            available |= out[column].notna()

    out["capacity_available"] = available

    return out


# ---------------------------------------------------------------------
# Capacity bands
# ---------------------------------------------------------------------

def add_power_capacity_bands(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create broad power-capacity bands.

    Bands:
        no_capacity
        small       < 100 MW
        medium      100-499 MW
        large       500-999 MW
        very_large  >= 1000 MW
    """
    if NORMALIZED_CAPACITY_MW not in df.columns:
        raise ValueError(
            "Missing capacity_mw column."
        )

    out = df.copy()

    mw = out[NORMALIZED_CAPACITY_MW]

    conditions = [
        mw.isna(),
        mw < 100,
        mw < 500,
        mw < 1000,
    ]

    choices = [
        "no_capacity",
        "small",
        "medium",
        "large",
    ]

    out["power_capacity_band"] = np.select(
        conditions,
        choices,
        default="very_large",
    )

    return out


# ---------------------------------------------------------------------
# Main feature builder
# ---------------------------------------------------------------------

def build_facility_capacity_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the complete facility-capacity feature set.
    """
    out = extract_capacity_components(df)

    out = add_capacity_mw(out)

    out = add_capacity_tonnes_per_year(out)

    out = add_capacity_bpd(out)

    out = add_capacity_availability(out)

    out = add_power_capacity_bands(out)

    return out


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def facility_capacity_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Return capacity coverage statistics.
    """
    if "capacity_available" not in df.columns:
        raise ValueError(
            "Missing capacity_available column."
        )

    return {
        "facility_count": int(len(df)),
        "capacity_available_count": int(
            df["capacity_available"].sum()
        ),
        "capacity_missing_count": int(
            (~df["capacity_available"]).sum()
        ),
        "power_capacity_count": int(
            df[NORMALIZED_CAPACITY_MW].notna().sum()
        ),
        "production_capacity_count": int(
            df[
                NORMALIZED_CAPACITY_TPY
            ].notna().sum()
        ),
        "oil_capacity_count": int(
            df[
                NORMALIZED_CAPACITY_BPD
            ].notna().sum()
        ),
    }