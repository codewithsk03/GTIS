"""
Thermo-Guard
Group 2 - Context Intelligence
Feature Engineering

Industrial-context feature engineering for thermal events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Industrial feature groups
# ---------------------------------------------------------------------

INDUSTRIAL_NUMERIC_FEATURES = [
    "facility_distance_km",
    "facility_proximity_score",
    "facility_density_1km",
    "facility_density_5km",
    "facility_density_10km",
    "industrial_zone_context_score",
    "capacity_mw",
    "capacity_tonnes_per_year",
    "capacity_barrels_per_day",
]

INDUSTRIAL_BOOLEAN_FEATURES = [
    "facility_capacity_available",
    "facility_within_1km",
    "facility_within_5km",
    "facility_within_10km",
]

FACILITY_TYPE_MAP = {
    "power_plant": "power",
    "refinery": "refinery",
    "steel_plant": "steel",
    "cement_plant": "cement",
    "mine": "mining",
    "gas_facility": "gas",
    "lng_terminal": "lng",
    "industrial_zone": "industrial_zone",
}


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
# Facility proximity features
# ---------------------------------------------------------------------

def build_facility_proximity_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Create normalized facility proximity features."""

    result = events.copy()

    distance = _numeric(
        result,
        "facility_distance_km",
    )

    if "facility_proximity_score" not in result.columns:
        result["facility_proximity_score"] = (
            np.exp(-distance / 10.0)
        )

    result["facility_proximity_score"] = (
        pd.to_numeric(
            result["facility_proximity_score"],
            errors="coerce",
        )
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    result["facility_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["facility_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["facility_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    return result


# ---------------------------------------------------------------------
# Facility type encoding
# ---------------------------------------------------------------------

def encode_facility_type(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Create one-hot facility-type indicators."""

    result = events.copy()

    if "facility_type" not in result.columns:
        result["facility_type"] = "unknown"

    facility_type = (
        result["facility_type"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    for raw_type, short_type in FACILITY_TYPE_MAP.items():
        result[
            f"facility_type_{short_type}"
        ] = (
            facility_type == raw_type
        )

    result["facility_type_unknown"] = (
        ~facility_type.isin(
            FACILITY_TYPE_MAP.keys()
        )
        | facility_type.eq("unknown")
    )

    return result


# ---------------------------------------------------------------------
# Facility status encoding
# ---------------------------------------------------------------------

def encode_facility_status(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Create facility-status indicators."""

    result = events.copy()

    if "facility_status" not in result.columns:
        result["facility_status"] = "unknown"

    status = (
        result["facility_status"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    status_values = [
        "operational",
        "under_construction",
        "planned",
        "temporarily_closed",
        "retired",
        "unknown",
    ]

    for value in status_values:
        result[
            f"facility_status_{value}"
        ] = (
            status == value
        )

    return result


# ---------------------------------------------------------------------
# Facility capacity
# ---------------------------------------------------------------------

def build_capacity_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Create normalized capacity availability features."""

    result = events.copy()

    if "capacity_mw" in result.columns:
        result["capacity_mw"] = _numeric(
            result,
            "capacity_mw",
        ).clip(lower=0.0)

    if "capacity_tonnes_per_year" in result.columns:
        result["capacity_tonnes_per_year"] = _numeric(
            result,
            "capacity_tonnes_per_year",
        ).clip(lower=0.0)

    if "capacity_barrels_per_day" in result.columns:
        result["capacity_barrels_per_day"] = _numeric(
            result,
            "capacity_barrels_per_day",
        ).clip(lower=0.0)

    if "facility_capacity_available" not in result.columns:
        available_columns = [
            column
            for column in [
                "capacity_mw",
                "capacity_tonnes_per_year",
                "capacity_barrels_per_day",
            ]
            if column in result.columns
        ]

        if available_columns:
            result["facility_capacity_available"] = (
                result[available_columns]
                .notna()
                .any(axis=1)
            )
        else:
            result["facility_capacity_available"] = False

    result["facility_capacity_available"] = (
        result["facility_capacity_available"]
        .fillna(False)
        .astype(bool)
    )

    return result


# ---------------------------------------------------------------------
# Facility density
# ---------------------------------------------------------------------

def build_facility_density_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize facility-density features."""

    result = events.copy()

    for radius in [1, 5, 10]:
        column = f"facility_density_{radius}km"

        if column in result.columns:
            result[column] = (
                _numeric(result, column)
                .clip(lower=0.0)
            )

        else:
            result[column] = 0.0

    result["industrial_facility_density_signal"] = (
        np.log1p(
            result["facility_density_10km"]
        ) / np.log(11.0)
    ).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Industrial zone context
# ---------------------------------------------------------------------

def build_industrial_zone_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize industrial-zone context."""

    result = events.copy()

    if "industrial_zone_context_score" not in result.columns:
        result["industrial_zone_context_score"] = 0.0

    result["industrial_zone_context_score"] = (
        _numeric(
            result,
            "industrial_zone_context_score",
        )
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    if "industrial_zone_context" in result.columns:
        result["industrial_zone_present"] = (
            result["industrial_zone_context"]
            .astype(str)
            .str.lower()
            .str.strip()
            .ne("no_industrial_context")
        )
    else:
        result["industrial_zone_present"] = (
            result["industrial_zone_context_score"]
            > 0.0
        )

    result["industrial_zone_present"] = (
        result["industrial_zone_present"]
        .fillna(False)
        .astype(bool)
    )

    return result


# ---------------------------------------------------------------------
# Combined industrial signal
# ---------------------------------------------------------------------

def calculate_industrial_context_signal(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a consolidated industrial-context signal.

    This is a contextual feature, not the final classification.
    """

    result = events.copy()

    components = []

    for column in [
        "facility_proximity_score",
        "industrial_facility_density_signal",
        "industrial_zone_context_score",
    ]:
        if column in result.columns:
            components.append(
                _numeric(
                    result,
                    column,
                ).fillna(0.0)
            )

    if components:
        component_matrix = pd.concat(
            components,
            axis=1,
        )

        signal = (
            0.50 * component_matrix.iloc[:, 0]
            + 0.25 * component_matrix.iloc[:, 1]
            + 0.25 * component_matrix.iloc[:, 2]
        ).clip(0.0, 1.0)

    else:
        signal = pd.Series(
            0.0,
            index=result.index,
        )

    result["industrial_feature_signal"] = signal

    result["industrial_feature_strength"] = np.select(
        [
            signal < 0.20,
            signal < 0.50,
            signal < 0.75,
            signal >= 0.75,
        ],
        [
            "low",
            "moderate",
            "high",
            "very_high",
        ],
        default="unknown",
    )

    return result


# ---------------------------------------------------------------------
# Complete builder
# ---------------------------------------------------------------------

def build_industrial_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Build the complete industrial feature set."""

    result = events.copy()

    result = build_facility_proximity_features(
        result
    )

    result = encode_facility_type(
        result
    )

    result = encode_facility_status(
        result
    )

    result = build_capacity_features(
        result
    )

    result = build_facility_density_features(
        result
    )

    result = build_industrial_zone_features(
        result
    )

    result = calculate_industrial_context_signal(
        result
    )

    return result


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_industrial_features(
    events: pd.DataFrame,
) -> dict:
    """Validate industrial feature output."""

    required = [
        "event_id",
        "facility_proximity_score",
        "facility_within_1km",
        "facility_within_5km",
        "facility_within_10km",
        "industrial_facility_density_signal",
        "industrial_zone_context_score",
        "industrial_feature_signal",
        "industrial_feature_strength",
    ]

    missing = [
        column
        for column in required
        if column not in events.columns
    ]

    score_columns = [
        "facility_proximity_score",
        "industrial_facility_density_signal",
        "industrial_zone_context_score",
        "industrial_feature_signal",
    ]

    score_checks = {}

    for column in score_columns:
        if column not in events.columns:
            continue

        values = _numeric(
            events,
            column,
        )

        score_checks[column] = bool(
            values.notna().all()
            and values.between(0.0, 1.0).all()
        )

    boolean_columns = [
        "facility_within_1km",
        "facility_within_5km",
        "facility_within_10km",
        "facility_capacity_available",
        "industrial_zone_present",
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

    valid = (
        len(missing) == 0
        and events["event_id"].is_unique
        and all(score_checks.values())
        and all(boolean_checks.values())
    )

    return {
        "valid": bool(valid),
        "event_count": int(len(events)),
        "feature_count": int(len(events.columns)),
        "missing_columns": missing,
        "score_checks": score_checks,
        "boolean_checks": boolean_checks,
    }


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def industrial_features_summary(
    events: pd.DataFrame,
) -> dict:
    """Return industrial feature statistics."""

    signal = _numeric(
        events,
        "industrial_feature_signal",
    )

    return {
        "event_count": int(len(events)),
        "mean_industrial_signal": (
            float(signal.mean())
            if signal.notna().any()
            else np.nan
        ),
        "max_industrial_signal": (
            float(signal.max())
            if signal.notna().any()
            else np.nan
        ),
        "strength_distribution": (
            events[
                "industrial_feature_strength"
            ]
            .value_counts()
            .to_dict()
            if "industrial_feature_strength"
            in events.columns
            else {}
        ),
    }