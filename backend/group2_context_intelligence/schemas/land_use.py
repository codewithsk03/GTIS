"""
Thermo-Guard
Group 2 - Context Intelligence
Schemas

Canonical schema and validation utilities for land-use context output.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Required output fields
# ---------------------------------------------------------------------

REQUIRED_LAND_USE_COLUMNS = [
    "event_id",
    "dominant_land_use_type",
    "dominant_land_use_score",
    "mean_land_use_context_score",
    "max_land_use_context_score",
    "land_use_context_coverage",
    "overall_land_use_context_score",
    "overall_land_use_context_category",
    "dominant_thermal_land_use",
    "dominant_thermal_land_use_score",
    "thermal_land_use_association",
    "industrial_context_signal",
    "natural_context_signal",
    "industrial_vs_natural_ratio",
    "industrial_context_advantage",
    "industrial_context_dominant",
]


LAND_USE_TYPES = {
    "agricultural",
    "bare_land",
    "commercial",
    "forest_vegetation",
    "industrial",
    "mining",
    "urban_residential",
    "water",
    "unknown",
}


LAND_USE_CONTEXT_CATEGORIES = {
    "low_land_use_context",
    "moderate_land_use_context",
    "high_land_use_context",
    "very_high_land_use_context",
    "unknown",
}


THERMAL_ASSOCIATION_CATEGORIES = {
    "no_association",
    "weak_association",
    "moderate_association",
    "strong_association",
    "unknown",
}


# ---------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------

def validate_land_use_schema(
    events: pd.DataFrame,
    required_columns: list[str] | None = None,
) -> dict[str, Any]:
    """
    Validate the structure and value ranges of land-use output.
    """

    if not isinstance(events, pd.DataFrame):
        return {
            "valid": False,
            "error": "Input must be a pandas DataFrame",
        }

    columns = (
        required_columns
        if required_columns is not None
        else REQUIRED_LAND_USE_COLUMNS
    )

    missing_columns = [
        column
        for column in columns
        if column not in events.columns
    ]

    checks: dict[str, bool] = {}

    checks["is_dataframe"] = True
    checks["not_empty"] = not events.empty
    checks["event_id_present"] = "event_id" in events.columns

    if "event_id" in events.columns:
        checks["event_id_unique"] = bool(
            events["event_id"].is_unique
        )
        checks["event_id_non_null"] = bool(
            events["event_id"].notna().all()
        )
    else:
        checks["event_id_unique"] = False
        checks["event_id_non_null"] = False

    range_columns = [
        "dominant_land_use_score",
        "mean_land_use_context_score",
        "max_land_use_context_score",
        "land_use_context_coverage",
        "overall_land_use_context_score",
        "dominant_thermal_land_use_score",
        "thermal_intensity_normalized",
        "industrial_context_signal",
        "natural_context_signal",
    ]

    range_checks = {}

    for column in range_columns:
        if column not in events.columns:
            continue

        values = pd.to_numeric(
            events[column],
            errors="coerce",
        )

        range_checks[column] = bool(
            values.notna().all()
            and values.between(0.0, 1.0).all()
        )

    checks["range_values_valid"] = all(
        range_checks.values()
    ) if range_checks else True

    category_checks = {}

    if "dominant_land_use_type" in events.columns:
        category_checks[
            "dominant_land_use_type"
        ] = bool(
            events["dominant_land_use_type"]
            .isin(LAND_USE_TYPES)
            .all()
        )

    if "overall_land_use_context_category" in events.columns:
        category_checks[
            "overall_land_use_context_category"
        ] = bool(
            events[
                "overall_land_use_context_category"
            ]
            .isin(LAND_USE_CONTEXT_CATEGORIES)
            .all()
        )

    if "thermal_land_use_association" in events.columns:
        category_checks[
            "thermal_land_use_association"
        ] = bool(
            events[
                "thermal_land_use_association"
            ]
            .isin(THERMAL_ASSOCIATION_CATEGORIES)
            .all()
        )

    checks["categories_valid"] = all(
        category_checks.values()
    ) if category_checks else True

    if "industrial_context_dominant" in events.columns:
        checks["industrial_flag_boolean"] = (
            pd.api.types.is_bool_dtype(
                events["industrial_context_dominant"]
            )
        )
    else:
        checks["industrial_flag_boolean"] = True

    valid = (
        len(missing_columns) == 0
        and all(checks.values())
    )

    return {
        "valid": bool(valid),
        "event_count": int(len(events)),
        "missing_columns": missing_columns,
        "checks": checks,
        "range_checks": range_checks,
        "category_checks": category_checks,
    }


# ---------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------

def normalize_land_use_schema(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize land-use output types and numeric ranges.

    This function does not create missing analytical features.
    """

    result = events.copy()

    numeric_columns = [
        "dominant_land_use_score",
        "mean_land_use_context_score",
        "max_land_use_context_score",
        "land_use_context_coverage",
        "overall_land_use_context_score",
        "dominant_thermal_land_use_score",
        "thermal_intensity_normalized",
        "industrial_context_signal",
        "natural_context_signal",
        "industrial_vs_natural_ratio",
        "industrial_context_advantage",
    ]

    for column in numeric_columns:
        if column in result.columns:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )

    bounded_columns = [
        "dominant_land_use_score",
        "mean_land_use_context_score",
        "max_land_use_context_score",
        "land_use_context_coverage",
        "overall_land_use_context_score",
        "dominant_thermal_land_use_score",
        "thermal_intensity_normalized",
        "industrial_context_signal",
        "natural_context_signal",
    ]

    for column in bounded_columns:
        if column in result.columns:
            result[column] = result[column].clip(
                0.0,
                1.0,
            )

    if "industrial_context_dominant" in result.columns:
        result["industrial_context_dominant"] = (
            result["industrial_context_dominant"]
            .fillna(False)
            .astype(bool)
        )

    return result


# ---------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------

def select_land_use_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return the canonical land-use feature subset.

    Extra columns are intentionally excluded.
    """

    available = [
        column
        for column in REQUIRED_LAND_USE_COLUMNS
        if column in events.columns
    ]

    return events[available].copy()


# ---------------------------------------------------------------------
# Schema summary
# ---------------------------------------------------------------------

def land_use_schema_summary(
    events: pd.DataFrame,
) -> dict[str, Any]:
    """Return schema-level statistics."""

    validation = validate_land_use_schema(
        events
    )

    summary = {
        "valid": validation["valid"],
        "event_count": validation["event_count"],
        "column_count": int(len(events.columns)),
        "required_column_count": int(
            len(REQUIRED_LAND_USE_COLUMNS)
        ),
        "missing_required_columns": validation[
            "missing_columns"
        ],
    }

    if "dominant_land_use_type" in events.columns:
        summary["dominant_land_use_types"] = (
            events[
                "dominant_land_use_type"
            ]
            .value_counts()
            .to_dict()
        )

    if "overall_land_use_context_category" in events.columns:
        summary["context_categories"] = (
            events[
                "overall_land_use_context_category"
            ]
            .value_counts()
            .to_dict()
        )

    if "thermal_land_use_association" in events.columns:
        summary["thermal_associations"] = (
            events[
                "thermal_land_use_association"
            ]
            .value_counts()
            .to_dict()
        )

    return summary