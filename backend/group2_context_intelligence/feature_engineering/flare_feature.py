"""
Thermo-Guard
Group 2 - Context Intelligence
Feature Engineering

Flare-context feature engineering for thermal events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


FLARE_NUMERIC_FEATURES = [
    "flare_distance_km",
    "flare_proximity_score",
    "flare_anomaly_score",
    "flare_fire_differentiation_score",
    "flare_intensity",
    "flare_frp",
    "nightfire_temperature_k",
    "nightfire_frp",
]

FLARE_BOOLEAN_FEATURES = [
    "flare_match",
    "routine_flare",
]

FLARE_TYPE_MAP = {
    "gas": "gas",
    "oil": "oil",
    "refinery": "refinery",
    "industrial": "industrial",
    "lng": "lng",
    "unknown": "unknown",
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
# Flare proximity
# ---------------------------------------------------------------------

def build_flare_proximity_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Build normalized flare proximity features."""

    result = events.copy()

    distance = _numeric(
        result,
        "flare_distance_km",
    )

    if "flare_proximity_score" not in result.columns:
        result["flare_proximity_score"] = (
            np.exp(-distance / 10.0)
        )

    result["flare_proximity_score"] = (
        _numeric(
            result,
            "flare_proximity_score",
        )
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    result["flare_within_1km"] = (
        distance <= 1.0
    ).fillna(False)

    result["flare_within_5km"] = (
        distance <= 5.0
    ).fillna(False)

    result["flare_within_10km"] = (
        distance <= 10.0
    ).fillna(False)

    return result


# ---------------------------------------------------------------------
# Flare matching
# ---------------------------------------------------------------------

def normalize_flare_match(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize flare-match information."""

    result = events.copy()

    if "flare_match" not in result.columns:
        result["flare_match"] = (
            result["flare_distance_km"]
            .notna()
            if "flare_distance_km" in result.columns
            else False
        )

    result["flare_match"] = (
        result["flare_match"]
        .fillna(False)
        .astype(bool)
    )

    if "routine_flare" not in result.columns:
        result["routine_flare"] = False

    result["routine_flare"] = (
        result["routine_flare"]
        .fillna(False)
        .astype(bool)
    )

    return result


# ---------------------------------------------------------------------
# Flare anomaly
# ---------------------------------------------------------------------

def build_flare_anomaly_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize flare anomaly scores."""

    result = events.copy()

    if "flare_anomaly_score" not in result.columns:
        result["flare_anomaly_score"] = 0.0

    result["flare_anomaly_score"] = (
        _numeric(
            result,
            "flare_anomaly_score",
        )
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    if "flare_fire_differentiation_score" not in result.columns:
        result["flare_fire_differentiation_score"] = 0.0

    result["flare_fire_differentiation_score"] = (
        _numeric(
            result,
            "flare_fire_differentiation_score",
        )
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


# ---------------------------------------------------------------------
# Nightfire features
# ---------------------------------------------------------------------

def build_nightfire_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize VIIRS Nightfire-derived features."""

    result = events.copy()

    for column in [
        "nightfire_temperature_k",
        "nightfire_frp",
        "flare_intensity",
        "flare_frp",
    ]:
        if column in result.columns:
            result[column] = (
                _numeric(
                    result,
                    column,
                )
                .replace(
                    [np.inf, -np.inf],
                    np.nan,
                )
                .clip(lower=0.0)
            )

    return result


# ---------------------------------------------------------------------
# Routine versus abnormal flare
# ---------------------------------------------------------------------

def calculate_flare_behavior_signal(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate a flare-behavior signal.

    High routine-flare behavior reduces the likelihood that a
    thermal observation represents an abnormal flare event.
    """

    result = events.copy()

    match = (
        result["flare_match"]
        .astype(float)
        if "flare_match" in result.columns
        else pd.Series(
            0.0,
            index=result.index,
        )
    )

    routine = (
        result["routine_flare"]
        .astype(float)
        if "routine_flare" in result.columns
        else pd.Series(
            0.0,
            index=result.index,
        )
    )

    anomaly = _numeric(
        result,
        "flare_anomaly_score",
    ).fillna(0.0)

    differentiation = _numeric(
        result,
        "flare_fire_differentiation_score",
    ).fillna(0.0)

    result["flare_routine_signal"] = (
        (0.60 * match) + (0.40 * routine)
    ).clip(0.0, 1.0)

    result["flare_abnormal_signal"] = (
        (
            0.45 * anomaly
            + 0.35 * differentiation
            + 0.20 * match
        )
        .clip(0.0, 1.0)
    )

    return result


# ---------------------------------------------------------------------
# Fire-versus-flare contextual signal
# ---------------------------------------------------------------------

def calculate_fire_flare_signal(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a flare-context signal for downstream classification.

    Higher values indicate stronger evidence that the thermal
    observation is associated with a flare context.
    """

    result = events.copy()

    proximity = _numeric(
        result,
        "flare_proximity_score",
    ).fillna(0.0)

    match = (
        result["flare_match"].astype(float)
        if "flare_match" in result.columns
        else pd.Series(
            0.0,
            index=result.index,
        )
    )

    routine = (
        result["routine_flare"].astype(float)
        if "routine_flare" in result.columns
        else pd.Series(
            0.0,
            index=result.index,
        )
    )

    anomaly = _numeric(
        result,
        "flare_anomaly_score",
    ).fillna(0.0)

    result["flare_context_signal"] = (
        0.40 * proximity
        + 0.30 * match
        + 0.20 * routine
        + 0.10 * anomaly
    ).clip(0.0, 1.0)

    result["abnormal_flare_signal"] = (
        result["flare_context_signal"]
        * (1.0 - routine)
    ).clip(0.0, 1.0)

    return result


# ---------------------------------------------------------------------
# Complete builder
# ---------------------------------------------------------------------

def build_flare_features(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Build the complete flare feature set."""

    result = events.copy()

    result = build_flare_proximity_features(
        result
    )

    result = normalize_flare_match(
        result
    )

    result = build_flare_anomaly_features(
        result
    )

    result = build_nightfire_features(
        result
    )

    result = calculate_flare_behavior_signal(
        result
    )

    result = calculate_fire_flare_signal(
        result
    )

    return result


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_flare_features(
    events: pd.DataFrame,
) -> dict:
    """Validate flare feature output."""

    required = [
        "event_id",
        "flare_proximity_score",
        "flare_within_1km",
        "flare_within_5km",
        "flare_within_10km",
        "flare_match",
        "routine_flare",
        "flare_anomaly_score",
        "flare_fire_differentiation_score",
        "flare_routine_signal",
        "flare_abnormal_signal",
        "flare_context_signal",
        "abnormal_flare_signal",
    ]

    missing = [
        column
        for column in required
        if column not in events.columns
    ]

    score_columns = [
        "flare_proximity_score",
        "flare_anomaly_score",
        "flare_fire_differentiation_score",
        "flare_routine_signal",
        "flare_abnormal_signal",
        "flare_context_signal",
        "abnormal_flare_signal",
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
        "flare_match",
        "routine_flare",
        "flare_within_1km",
        "flare_within_5km",
        "flare_within_10km",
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

def flare_features_summary(
    events: pd.DataFrame,
) -> dict:
    """Return flare feature statistics."""

    context_signal = _numeric(
        events,
        "flare_context_signal",
    )

    abnormal_signal = _numeric(
        events,
        "abnormal_flare_signal",
    )

    return {
        "event_count": int(len(events)),
        "flare_matched_events": int(
            events["flare_match"].sum()
            if "flare_match" in events.columns
            else 0
        ),
        "routine_flare_events": int(
            events["routine_flare"].sum()
            if "routine_flare" in events.columns
            else 0
        ),
        "mean_flare_context_signal": (
            float(context_signal.mean())
            if context_signal.notna().any()
            else np.nan
        ),
        "mean_abnormal_flare_signal": (
            float(abnormal_signal.mean())
            if abnormal_signal.notna().any()
            else np.nan
        ),
    }