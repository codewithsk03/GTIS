"""
Industrial Facility Status Intelligence
----------------------------------------

Group 2: Context Intelligence

Purpose
-------
Standardize operational-status labels from industrial facility
datasets into a common taxonomy.

This module does not infer facility status from thermal activity.
Missing or unsupported status labels are assigned as "unknown".
"""

from __future__ import annotations

import pandas as pd


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

FACILITY_STATUS_COLUMN = "status"

UNKNOWN_STATUS = "unknown"

CANONICAL_STATUSES = (
    "operational",
    "under_construction",
    "planned",
    "temporarily_closed",
    "retired",
    "unknown",
)


# ---------------------------------------------------------------------
# Status aliases
# ---------------------------------------------------------------------

STATUS_ALIASES = {
    # Operational
    "operational": "operational",
    "operating": "operational",
    "active": "operational",
    "in operation": "operational",
    "in-service": "operational",
    "in service": "operational",
    "running": "operational",

    # Construction
    "under construction": "under_construction",
    "under-construction": "under_construction",
    "construction": "under_construction",
    "constructing": "under_construction",
    "building": "under_construction",

    # Planned
    "planned": "planned",
    "proposed": "planned",
    "announced": "planned",
    "pre-construction": "planned",
    "pre construction": "planned",

    # Temporarily closed / inactive
    "temporarily closed": "temporarily_closed",
    "temporary closure": "temporarily_closed",
    "temporarily inactive": "temporarily_closed",
    "shutdown": "temporarily_closed",
    "shut down": "temporarily_closed",
    "inactive": "temporarily_closed",
    "offline": "temporarily_closed",

    # Retired
    "retired": "retired",
    "decommissioned": "retired",
    "closed permanently": "retired",
    "permanently closed": "retired",
    "abandoned": "retired",

    # Unknown
    "unknown": "unknown",
    "n/a": "unknown",
    "na": "unknown",
    "not available": "unknown",
    "not known": "unknown",
}


# ---------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------

def _normalize_status_text(
    value: object,
) -> str:
    """
    Normalize raw status text for comparison.
    """
    if value is None or pd.isna(value):
        return ""

    text = str(value).strip().lower()

    text = (
        text
        .replace("_", " ")
        .replace("-", " ")
        .replace("/", " ")
    )

    return " ".join(text.split())


# ---------------------------------------------------------------------
# Lookup tables
# ---------------------------------------------------------------------

_NORMALIZED_ALIASES = {
    _normalize_status_text(alias): canonical
    for alias, canonical in STATUS_ALIASES.items()
}

_NORMALIZED_CANONICAL_STATUSES = {
    _normalize_status_text(status): status
    for status in CANONICAL_STATUSES
}


# ---------------------------------------------------------------------
# Single-value normalization
# ---------------------------------------------------------------------

def normalize_status_text(
    value: object,
) -> str:
    """
    Convert one raw facility-status value into a canonical status.

    Unsupported or missing values become "unknown".
    """
    normalized = _normalize_status_text(value)

    if not normalized:
        return UNKNOWN_STATUS

    if normalized in _NORMALIZED_CANONICAL_STATUSES:
        return _NORMALIZED_CANONICAL_STATUSES[normalized]

    if normalized in _NORMALIZED_ALIASES:
        return _NORMALIZED_ALIASES[normalized]

    return UNKNOWN_STATUS


# ---------------------------------------------------------------------
# DataFrame normalization
# ---------------------------------------------------------------------

def normalize_facility_status(
    df: pd.DataFrame,
    source_column: str = FACILITY_STATUS_COLUMN,
) -> pd.DataFrame:
    """
    Normalize facility status values.

    The original source status is preserved in
    ``facility_status_raw``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if source_column not in df.columns:
        raise ValueError(
            f"Missing facility status column: {source_column}"
        )

    out = df.copy()

    out["facility_status_raw"] = out[
        source_column
    ].copy()

    out[FACILITY_STATUS_COLUMN] = out[
        source_column
    ].map(normalize_status_text)

    return out


# ---------------------------------------------------------------------
# Boolean status flags
# ---------------------------------------------------------------------

def add_facility_status_flags(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add boolean indicators for canonical facility statuses.
    """
    if FACILITY_STATUS_COLUMN not in df.columns:
        raise ValueError(
            "Missing standardized status column."
        )

    out = df.copy()

    for status in CANONICAL_STATUSES:

        if status == UNKNOWN_STATUS:
            column_name = "is_unknown_facility_status"
        else:
            column_name = f"is_{status}"

        out[column_name] = (
            out[FACILITY_STATUS_COLUMN]
            == status
        )

    return out


# ---------------------------------------------------------------------
# Operational indicator
# ---------------------------------------------------------------------

def add_operational_indicator(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add a conservative operational indicator.

    True  -> explicitly identified as operational
    False -> all other states, including unknown
    """
    if FACILITY_STATUS_COLUMN not in df.columns:
        raise ValueError(
            "Missing standardized status column."
        )

    out = df.copy()

    out["facility_is_operational"] = (
        out[FACILITY_STATUS_COLUMN]
        == "operational"
    )

    return out


# ---------------------------------------------------------------------
# Status activity group
# ---------------------------------------------------------------------

def add_status_activity_group(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add a broader activity classification.

    Groups:
        active
        inactive
        future
        retired
        unknown
    """
    if FACILITY_STATUS_COLUMN not in df.columns:
        raise ValueError(
            "Missing standardized status column."
        )

    activity_map = {
        "operational": "active",
        "under_construction": "future",
        "planned": "future",
        "temporarily_closed": "inactive",
        "retired": "retired",
        "unknown": "unknown",
    }

    out = df.copy()

    out["facility_activity_group"] = (
        out[FACILITY_STATUS_COLUMN]
        .map(activity_map)
        .fillna("unknown")
    )

    return out


# ---------------------------------------------------------------------
# Status quality
# ---------------------------------------------------------------------

def add_status_source_quality(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add a data-quality indicator for facility status.

    This is not a probability or confidence score.
    """
    if FACILITY_STATUS_COLUMN not in df.columns:
        raise ValueError(
            "Missing standardized status column."
        )

    out = df.copy()

    out["facility_status_known"] = (
        out[FACILITY_STATUS_COLUMN]
        != UNKNOWN_STATUS
    )

    out["facility_status_quality"] = (
        out["facility_status_known"]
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

def build_facility_status_features(
    df: pd.DataFrame,
    source_column: str = FACILITY_STATUS_COLUMN,
) -> pd.DataFrame:
    """
    Build the complete facility-status feature set.
    """
    out = normalize_facility_status(
        df,
        source_column=source_column,
    )

    out = add_facility_status_flags(out)

    out = add_operational_indicator(out)

    out = add_status_activity_group(out)

    out = add_status_source_quality(out)

    return out


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def facility_status_summary(
    df: pd.DataFrame,
) -> dict:
    """
    Return facility-status distribution statistics.
    """
    if FACILITY_STATUS_COLUMN not in df.columns:
        raise ValueError(
            "Missing standardized status column."
        )

    counts = (
        df[FACILITY_STATUS_COLUMN]
        .value_counts(dropna=False)
        .to_dict()
    )

    known_count = int(
        (
            df[FACILITY_STATUS_COLUMN]
            != UNKNOWN_STATUS
        ).sum()
    )

    return {
        "facility_count": int(len(df)),
        "known_status_count": known_count,
        "unknown_status_count": int(
            len(df) - known_count
        ),
        "unique_statuses": int(
            df[FACILITY_STATUS_COLUMN]
            .nunique(dropna=False)
        ),
        "operational_count": int(
            (
                df[FACILITY_STATUS_COLUMN]
                == "operational"
            ).sum()
        ),
        "status_distribution": counts,
    }