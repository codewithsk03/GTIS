"""
Thermo-Guard
Group 2 - Context Intelligence
Feature Engineering

Central feature builder for Group 2 contextual intelligence.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------

INDUSTRIAL_FEATURES = [
    "facility_distance_km",
    "facility_proximity_score",
    "facility_density_1km",
    "facility_density_5km",
    "facility_density_10km",
    "industrial_zone_context_score",
    "facility_capacity_available",
]

FLARE_FEATURES = [
    "flare_distance_km",
    "flare_proximity_score",
    "flare_anomaly_score",
    "flare_fire_differentiation_score",
    "flare_match",
    "routine_flare",
]

LAND_USE_FEATURES = [
    "dominant_land_use_score",
    "overall_land_use_context_score",
    "dominant_thermal_land_use_score",
    "industrial_context_signal",
    "natural_context_signal",
    "industrial_context_advantage",
    "industrial_context_dominant",
]

WEATHER_FEATURES = [
    "temperature_c",
    "relative_humidity",
    "precipitation_mm",
    "wind_speed_mps",
    "wind_direction_deg",
    "fire_weather_score",
]

WILDFIRE_FEATURES = [
    "agricultural_burning_probability",
    "forest_fire_evidence_score",
    "natural_fire_probability",
    "fire_spread_score",
    "gwis_correlation_score",
    "burned_area_evidence",
    "post_fire_evidence",
]


FEATURE_GROUPS = {
    "industrial": INDUSTRIAL_FEATURES,
    "flare": FLARE_FEATURES,
    "land_use": LAND_USE_FEATURES,
    "weather": WEATHER_FEATURES,
    "wildfire": WILDFIRE_FEATURES,
}


BOUNDED_FEATURES = [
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


# ---------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------

def validate_feature_input(
    events: pd.DataFrame,
) -> None:
    """Validate feature-builder input."""

    if not isinstance(events, pd.DataFrame):
        raise TypeError(
            "events must be a pandas DataFrame"
        )

    if events.empty:
        raise ValueError(
            "events DataFrame cannot be empty"
        )

    if "event_id" not in events.columns:
        raise ValueError(
            "events must contain 'event_id'"
        )

    if events["event_id"].isna().any():
        raise ValueError(
            "event_id cannot contain missing values"
        )

    if events["event_id"].duplicated().any():
        raise ValueError(
            "event_id must be unique"
        )


# ---------------------------------------------------------------------
# Feature availability
# ---------------------------------------------------------------------

def get_available_features(
    events: pd.DataFrame,
) -> dict[str, list[str]]:
    """Return available features grouped by context."""

    availability = {}

    for group_name, columns in FEATURE_GROUPS.items():
        availability[group_name] = [
            column
            for column in columns
            if column in events.columns
        ]

    return availability


# ---------------------------------------------------------------------
# Numeric conversion
# ---------------------------------------------------------------------

def convert_numeric_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Convert analytical feature columns to numeric dtype."""

    result = events.copy()

    all_features = [
        feature
        for features in FEATURE_GROUPS.values()
        for feature in features
    ]

    for feature in all_features:
        if feature in result.columns:
            result[feature] = pd.to_numeric(
                result[feature],
                errors="coerce",
            )

    return result


# ---------------------------------------------------------------------
# Boolean conversion
# ---------------------------------------------------------------------

def normalize_boolean_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize boolean contextual features."""

    result = events.copy()

    boolean_features = [
        "flare_match",
        "routine_flare",
        "industrial_context_dominant",
        "burned_area_evidence",
        "post_fire_evidence",
        "facility_capacity_available",
    ]

    for feature in boolean_features:
        if feature not in result.columns:
            continue

        if pd.api.types.is_bool_dtype(
            result[feature]
        ):
            continue

        result[feature] = (
            result[feature]
            .fillna(False)
            .astype(bool)
        )

    return result


# ---------------------------------------------------------------------
# Bounded score normalization
# ---------------------------------------------------------------------

def normalize_bounded_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Keep probability/context scores within 0-1."""

    result = events.copy()

    for feature in BOUNDED_FEATURES:
        if feature not in result.columns:
            continue

        result[feature] = pd.to_numeric(
            result[feature],
            errors="coerce",
        )

        result[feature] = result[
            feature
        ].clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Missing feature indicators
# ---------------------------------------------------------------------

def add_feature_availability_flags(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Add context availability indicators."""

    result = events.copy()

    availability = get_available_features(
        result
    )

    for group_name, columns in availability.items():

        if not columns:
            result[
                f"{group_name}_context_available"
            ] = False
            result[
                f"{group_name}_feature_count"
            ] = 0
            continue

        result[
            f"{group_name}_context_available"
        ] = result[columns].notna().any(axis=1)

        result[
            f"{group_name}_feature_count"
        ] = result[columns].notna().sum(axis=1)

    return result


# ---------------------------------------------------------------------
# Context completeness
# ---------------------------------------------------------------------

def calculate_context_completeness(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate overall contextual feature availability."""

    result = events.copy()

    availability_columns = [
        f"{group}_context_available"
        for group in FEATURE_GROUPS
        if f"{group}_context_available"
        in result.columns
    ]

    if not availability_columns:
        result["context_completeness"] = 0.0
        return result

    result["context_completeness"] = (
        result[availability_columns]
        .astype(float)
        .mean(axis=1)
        .clip(0.0, 1.0)
    )

    return result


# ---------------------------------------------------------------------
# Context signal features
# ---------------------------------------------------------------------

def calculate_context_signals(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create high-level industrial and natural contextual signals.

    These are feature-engineering signals, not final predictions.
    """

    result = events.copy()

    industrial_components = []

    for column in [
        "industrial_context_signal",
        "industrial_zone_context_score",
        "facility_proximity_score",
        "flare_fire_differentiation_score",
    ]:
        if column in result.columns:
            industrial_components.append(
                pd.to_numeric(
                    result[column],
                    errors="coerce",
                ).fillna(0.0)
            )

    natural_components = []

    for column in [
        "natural_context_signal",
        "agricultural_burning_probability",
        "forest_fire_evidence_score",
        "natural_fire_probability",
        "fire_spread_score",
    ]:
        if column in result.columns:
            natural_components.append(
                pd.to_numeric(
                    result[column],
                    errors="coerce",
                ).fillna(0.0)
            )

    if industrial_components:
        industrial = pd.concat(
            industrial_components,
            axis=1,
        ).max(axis=1)
    else:
        industrial = pd.Series(
            0.0,
            index=result.index,
        )

    if natural_components:
        natural = pd.concat(
            natural_components,
            axis=1,
        ).max(axis=1)
    else:
        natural = pd.Series(
            0.0,
            index=result.index,
        )

    result["group2_industrial_signal"] = (
        industrial.clip(0.0, 1.0)
    )

    result["group2_natural_signal"] = (
        natural.clip(0.0, 1.0)
    )

    result["group2_industrial_natural_advantage"] = (
        industrial - natural
    ).clip(-1.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Final feature matrix
# ---------------------------------------------------------------------

def build_feature_matrix(
    events: pd.DataFrame,
    include_event_id: bool = True,
) -> pd.DataFrame:
    """
    Build the Group 2 feature matrix.

    Event identifiers are preserved by default because they are
    required for joining predictions and explanations later.
    """

    validate_feature_input(events)

    result = events.copy()

    result = convert_numeric_features(result)

    result = normalize_boolean_features(result)

    result = normalize_bounded_features(result)

    result = add_feature_availability_flags(result)

    result = calculate_context_completeness(result)

    result = calculate_context_signals(result)

    feature_columns = []

    if include_event_id:
        feature_columns.append("event_id")

    for columns in FEATURE_GROUPS.values():
        feature_columns.extend(
            [
                column
                for column in columns
                if column in result.columns
            ]
        )

    feature_columns.extend(
        [
            column
            for column in result.columns
            if (
                column.endswith(
                    "_context_available"
                )
                or column.endswith(
                    "_feature_count"
                )
            )
        ]
    )

    feature_columns.extend(
        [
            "context_completeness",
            "group2_industrial_signal",
            "group2_natural_signal",
            "group2_industrial_natural_advantage",
        ]
    )

    feature_columns = list(
        dict.fromkeys(feature_columns)
    )

    return result[feature_columns].copy()


# ---------------------------------------------------------------------
# Feature matrix validation
# ---------------------------------------------------------------------

def validate_feature_matrix(
    features: pd.DataFrame,
) -> dict[str, Any]:
    """Validate the final Group 2 feature matrix."""

    if not isinstance(features, pd.DataFrame):
        return {
            "valid": False,
            "error": "Input must be a DataFrame",
        }

    checks = {
        "not_empty": not features.empty,
        "event_id_present": (
            "event_id" in features.columns
        ),
    }

    if "event_id" in features.columns:
        checks["event_id_unique"] = bool(
            features["event_id"].is_unique
        )
        checks["event_id_non_null"] = bool(
            features["event_id"].notna().all()
        )
    else:
        checks["event_id_unique"] = False
        checks["event_id_non_null"] = False

    bounded_checks = {}

    for column in BOUNDED_FEATURES:
        if column not in features.columns:
            continue

        values = pd.to_numeric(
            features[column],
            errors="coerce",
        )

        bounded_checks[column] = bool(
            values.notna().all()
            and values.between(0.0, 1.0).all()
        )

    checks["bounded_features_valid"] = (
        all(bounded_checks.values())
        if bounded_checks
        else True
    )

    if "context_completeness" in features.columns:
        checks["completeness_valid"] = bool(
            features[
                "context_completeness"
            ].between(0.0, 1.0).all()
        )
    else:
        checks["completeness_valid"] = True

    return {
        "valid": bool(all(checks.values())),
        "event_count": int(len(features)),
        "feature_count": int(len(features.columns)),
        "checks": checks,
        "bounded_checks": bounded_checks,
    }


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def feature_builder_summary(
    features: pd.DataFrame,
) -> dict[str, Any]:
    """Return feature-builder statistics."""

    availability = get_available_features(
        features
    )

    return {
        "event_count": int(len(features)),
        "feature_count": int(len(features.columns)),
        "available_features": {
            group: len(columns)
            for group, columns in availability.items()
        },
        "mean_context_completeness": (
            float(
                features[
                    "context_completeness"
                ].mean()
            )
            if "context_completeness"
            in features.columns
            else np.nan
        ),
    }