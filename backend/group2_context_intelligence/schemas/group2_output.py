"""
Thermo-Guard
Group 2 - Context Intelligence
Schemas

Canonical Group 2 output schema and validation utilities.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Core Group 2 fields
# ---------------------------------------------------------------------

CORE_GROUP2_COLUMNS = [
    "event_id",
]


# ---------------------------------------------------------------------
# Context feature groups
# ---------------------------------------------------------------------

INDUSTRIAL_COLUMNS = [
    "matched_facility_id",
    "facility_distance_km",
    "facility_proximity_score",
    "facility_type",
    "facility_status",
    "facility_capacity_available",
    "facility_density_1km",
    "facility_density_5km",
    "facility_density_10km",
    "industrial_zone_context",
    "industrial_zone_density",
    "industrial_zone_context_score",
]


FLARE_COLUMNS = [
    "flare_match",
    "flare_distance_km",
    "flare_proximity_score",
    "routine_flare",
    "flare_anomaly_score",
    "flare_fire_differentiation_score",
]


LAND_USE_COLUMNS = [
    "dominant_land_use_type",
    "dominant_land_use_score",
    "overall_land_use_context_score",
    "dominant_thermal_land_use",
    "dominant_thermal_land_use_score",
    "thermal_land_use_association",
    "industrial_context_signal",
    "natural_context_signal",
    "industrial_context_advantage",
    "industrial_context_dominant",
]


WEATHER_COLUMNS = [
    "temperature_c",
    "relative_humidity",
    "precipitation_mm",
    "wind_speed_mps",
    "wind_direction_deg",
    "fire_weather_score",
]


WILDFIRE_COLUMNS = [
    "agricultural_burning_probability",
    "forest_fire_evidence_score",
    "natural_fire_probability",
    "fire_spread_score",
    "gwis_correlation_score",
    "burned_area_evidence",
    "post_fire_evidence",
]


# ---------------------------------------------------------------------
# Context groups
# ---------------------------------------------------------------------

CONTEXT_GROUPS = {
    "industrial": INDUSTRIAL_COLUMNS,
    "flare": FLARE_COLUMNS,
    "land_use": LAND_USE_COLUMNS,
    "weather": WEATHER_COLUMNS,
    "wildfire": WILDFIRE_COLUMNS,
}


# ---------------------------------------------------------------------
# Validation helpers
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


def validate_group2_output(
    events: pd.DataFrame,
    require_context_features: bool = False,
) -> dict[str, Any]:
    """
    Validate the Group 2 event-level output.

    By default only the core event identifier is mandatory.
    Context modules can be integrated incrementally.
    """

    if not isinstance(events, pd.DataFrame):
        return {
            "valid": False,
            "error": "Input must be a pandas DataFrame",
        }

    missing_core = [
        column
        for column in CORE_GROUP2_COLUMNS
        if column not in events.columns
    ]

    checks: dict[str, bool] = {}

    checks["not_empty"] = not events.empty
    checks["core_columns_present"] = (
        len(missing_core) == 0
    )

    if "event_id" in events.columns:
        checks["event_id_non_null"] = bool(
            events["event_id"].notna().all()
        )

        checks["event_id_unique"] = bool(
            events["event_id"].is_unique
        )
    else:
        checks["event_id_non_null"] = False
        checks["event_id_unique"] = False

    # -------------------------------------------------------------
    # Score validation
    # -------------------------------------------------------------

    score_columns = [
        "facility_proximity_score",
        "industrial_zone_context_score",
        "flare_proximity_score",
        "flare_anomaly_score",
        "flare_fire_differentiation_score",
        "dominant_land_use_score",
        "overall_land_use_context_score",
        "dominant_thermal_land_use_score",
        "industrial_context_signal",
        "natural_context_signal",
        "agricultural_burning_probability",
        "forest_fire_evidence_score",
        "natural_fire_probability",
        "fire_spread_score",
        "gwis_correlation_score",
    ]

    range_checks = {}

    for column in score_columns:
        if column not in events.columns:
            continue

        values = _numeric(
            events,
            column,
        )

        range_checks[column] = bool(
            values.notna().all()
            and values.between(0.0, 1.0).all()
        )

    checks["score_ranges_valid"] = (
        all(range_checks.values())
        if range_checks
        else True
    )

    # -------------------------------------------------------------
    # Boolean validation
    # -------------------------------------------------------------

    boolean_columns = [
        "industrial_context_dominant",
        "flare_match",
        "routine_flare",
        "burned_area_evidence",
        "post_fire_evidence",
    ]

    boolean_checks = {}

    for column in boolean_columns:
        if column not in events.columns:
            continue

        boolean_checks[column] = (
            pd.api.types.is_bool_dtype(
                events[column]
            )
        )

    checks["boolean_columns_valid"] = (
        all(boolean_checks.values())
        if boolean_checks
        else True
    )

    # -------------------------------------------------------------
    # Optional complete-context validation
    # -------------------------------------------------------------

    context_presence = {}

    for group_name, columns in CONTEXT_GROUPS.items():
        available = [
            column
            for column in columns
            if column in events.columns
        ]

        context_presence[group_name] = {
            "available": len(available),
            "expected": len(columns),
            "complete": len(available) == len(columns),
        }

    if require_context_features:
        checks["all_context_groups_complete"] = all(
            info["complete"]
            for info in context_presence.values()
        )
    else:
        checks["all_context_groups_complete"] = True

    valid = all(checks.values())

    return {
        "valid": bool(valid),
        "event_count": int(len(events)),
        "column_count": int(len(events.columns)),
        "missing_core_columns": missing_core,
        "checks": checks,
        "range_checks": range_checks,
        "boolean_checks": boolean_checks,
        "context_presence": context_presence,
    }


# ---------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------

def normalize_group2_output(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize Group 2 output data types and bounded scores.
    """

    result = events.copy()

    numeric_columns = [
        "facility_distance_km",
        "facility_proximity_score",
        "facility_density_1km",
        "facility_density_5km",
        "facility_density_10km",
        "industrial_zone_context_score",
        "flare_distance_km",
        "flare_proximity_score",
        "flare_anomaly_score",
        "flare_fire_differentiation_score",
        "dominant_land_use_score",
        "overall_land_use_context_score",
        "dominant_thermal_land_use_score",
        "industrial_context_signal",
        "natural_context_signal",
        "industrial_context_advantage",
        "temperature_c",
        "relative_humidity",
        "precipitation_mm",
        "wind_speed_mps",
        "wind_direction_deg",
        "fire_weather_score",
        "agricultural_burning_probability",
        "forest_fire_evidence_score",
        "natural_fire_probability",
        "fire_spread_score",
        "gwis_correlation_score",
    ]

    for column in numeric_columns:
        if column in result.columns:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )

    bounded_columns = [
        "facility_proximity_score",
        "industrial_zone_context_score",
        "flare_proximity_score",
        "flare_anomaly_score",
        "flare_fire_differentiation_score",
        "dominant_land_use_score",
        "overall_land_use_context_score",
        "dominant_thermal_land_use_score",
        "industrial_context_signal",
        "natural_context_signal",
        "fire_weather_score",
        "agricultural_burning_probability",
        "forest_fire_evidence_score",
        "natural_fire_probability",
        "fire_spread_score",
        "gwis_correlation_score",
    ]

    for column in bounded_columns:
        if column in result.columns:
            result[column] = result[column].clip(
                0.0,
                1.0,
            )

    boolean_columns = [
        "industrial_context_dominant",
        "flare_match",
        "routine_flare",
        "burned_area_evidence",
        "post_fire_evidence",
    ]

    for column in boolean_columns:
        if column in result.columns:
            result[column] = (
                result[column]
                .fillna(False)
                .astype(bool)
            )

    return result


# ---------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------

def get_available_group2_features(
    events: pd.DataFrame,
) -> list[str]:
    """Return all available Group 2 analytical features."""

    excluded = {
        "event_id",
    }

    return [
        column
        for column in events.columns
        if column not in excluded
    ]


def select_group2_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return Group 2 features while preserving event_id.

    This is the interface intended for Group 3 classification.
    """

    available = [
        column
        for column in events.columns
        if column == "event_id"
        or column in INDUSTRIAL_COLUMNS
        or column in FLARE_COLUMNS
        or column in LAND_USE_COLUMNS
        or column in WEATHER_COLUMNS
        or column in WILDFIRE_COLUMNS
    ]

    return events[available].copy()


# ---------------------------------------------------------------------
# Context coverage
# ---------------------------------------------------------------------

def calculate_context_coverage(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate how much contextual information is available."""

    result = events.copy()

    group_scores = []

    for columns in CONTEXT_GROUPS.values():
        available = [
            column
            for column in columns
            if column in result.columns
        ]

        if not available:
            continue

        present = result[available].notna().any(axis=1)

        group_scores.append(
            present.astype(float)
        )

    if group_scores:
        coverage = pd.concat(
            group_scores,
            axis=1,
        ).mean(axis=1)
    else:
        coverage = pd.Series(
            0.0,
            index=result.index,
        )

    result["group2_context_coverage"] = (
        coverage.clip(0.0, 1.0)
    )

    return result


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def group2_output_summary(
    events: pd.DataFrame,
) -> dict[str, Any]:
    """Return Group 2 output statistics."""

    validation = validate_group2_output(
        events
    )

    summary = {
        "valid": validation["valid"],
        "event_count": int(len(events)),
        "column_count": int(len(events.columns)),
        "context_coverage_mean": np.nan,
    }

    if "group2_context_coverage" in events.columns:
        summary["context_coverage_mean"] = float(
            events[
                "group2_context_coverage"
            ].mean()
        )

    for group_name, columns in CONTEXT_GROUPS.items():
        available = [
            column
            for column in columns
            if column in events.columns
        ]

        summary[f"{group_name}_features_available"] = (
            len(available)
        )

    return summary