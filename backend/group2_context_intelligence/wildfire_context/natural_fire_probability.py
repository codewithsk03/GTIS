"""
THERMO-GUARD - Group 2: Wildfire Context
Natural Fire Probability / Evidence Fusion

Purpose
-------
Fuses multiple wildfire-context signals into a normalized natural-fire
evidence score for downstream classification.

This module does NOT produce a calibrated statistical probability.
The resulting score is an evidence score used as a feature by the
downstream source-classification model.

Evidence sources
----------------
- agricultural burning
- burned area
- fire spread
- forest-fire evidence
- GWIS wildfire correlation

Main outputs
------------
- agricultural burning signal
- burned-area signal
- fire-spread signal
- forest-fire signal
- GWIS correlation signal
- natural-fire evidence score
- natural-fire context classification
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Default weights
# ---------------------------------------------------------------------

DEFAULT_WEIGHTS = {
    "agricultural_burning": 0.15,
    "burned_area": 0.15,
    "fire_spread": 0.20,
    "forest_fire": 0.25,
    "gwis_correlation": 0.25,
}


# ---------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------

def _validate_numeric(
    value: float,
    name: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    """Validate a numeric scalar."""

    if value is None:
        raise ValueError(f"{name} cannot be None")

    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")

    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")

    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")

    return value


def validate_signal(
    value: float,
    name: str = "signal",
) -> float:
    """Validate a normalized evidence signal."""

    return _validate_numeric(
        value,
        name,
        minimum=0.0,
        maximum=1.0,
    )


def validate_weights(
    weights: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """Validate natural-fire evidence weights."""

    if weights is None:
        weights = DEFAULT_WEIGHTS.copy()

    required = set(DEFAULT_WEIGHTS.keys())

    if set(weights.keys()) != required:
        raise ValueError(
            f"weights must contain exactly: {sorted(required)}"
        )

    validated = {}

    for key, value in weights.items():
        validated[key] = _validate_numeric(
            value,
            f"weight[{key}]",
            minimum=0.0,
            maximum=1.0,
        )

    total = sum(validated.values())

    if not np.isclose(total, 1.0, atol=1e-10):
        raise ValueError(
            f"weights must sum to 1.0; got {total}"
        )

    return validated


# ---------------------------------------------------------------------
# Individual evidence signals
# ---------------------------------------------------------------------

def calculate_agricultural_burning_signal(
    agricultural_burning_score: float,
) -> float:
    """
    Validate agricultural-burning evidence.
    """

    return validate_signal(
        agricultural_burning_score,
        "agricultural_burning_score",
    )


def calculate_burned_area_signal(
    burned_area_evidence_score: float,
) -> float:
    """
    Validate burned-area evidence.
    """

    return validate_signal(
        burned_area_evidence_score,
        "burned_area_evidence_score",
    )


def calculate_fire_spread_signal(
    fire_spread_evidence_score: float,
) -> float:
    """
    Validate fire-spread evidence.
    """

    return validate_signal(
        fire_spread_evidence_score,
        "fire_spread_evidence_score",
    )


def calculate_forest_fire_signal(
    forest_fire_evidence_score: float,
) -> float:
    """
    Validate forest-fire contextual evidence.
    """

    return validate_signal(
        forest_fire_evidence_score,
        "forest_fire_evidence_score",
    )


def calculate_gwis_correlation_signal(
    gwis_correlation_score: float,
) -> float:
    """
    Validate GWIS wildfire-correlation evidence.
    """

    return validate_signal(
        gwis_correlation_score,
        "gwis_correlation_score",
    )


# ---------------------------------------------------------------------
# Evidence fusion
# ---------------------------------------------------------------------

def calculate_natural_fire_evidence_score(
    agricultural_burning_signal: float,
    burned_area_signal: float,
    fire_spread_signal: float,
    forest_fire_signal: float,
    gwis_correlation_signal: float,
    weights: Optional[dict[str, float]] = None,
) -> float:
    """
    Fuse wildfire-context evidence into a normalized score.

    The output is an evidence score in [0, 1], not a calibrated
    probability.
    """

    weights = validate_weights(weights)

    signals = {
        "agricultural_burning": agricultural_burning_signal,
        "burned_area": burned_area_signal,
        "fire_spread": fire_spread_signal,
        "forest_fire": forest_fire_signal,
        "gwis_correlation": gwis_correlation_signal,
    }

    validated = {}

    for key, value in signals.items():
        validated[key] = validate_signal(
            value,
            key,
        )

    score = sum(
        validated[key] * weights[key]
        for key in validated
    )

    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------
# Context classification
# ---------------------------------------------------------------------

def classify_natural_fire_context(
    evidence_score: float,
) -> str:
    """
    Classify natural-fire contextual evidence.

    < 0.35 -> low
    < 0.60 -> moderate
    < 0.80 -> high
    >= 0.80 -> strong
    """

    score = validate_signal(
        evidence_score,
        "evidence_score",
    )

    if score < 0.35:
        return "low"

    if score < 0.60:
        return "moderate"

    if score < 0.80:
        return "high"

    return "strong"


# ---------------------------------------------------------------------
# Feature builder
# ---------------------------------------------------------------------

def build_natural_fire_features(
    event_id,
    agricultural_burning_score: float,
    burned_area_evidence_score: float,
    fire_spread_evidence_score: float,
    forest_fire_evidence_score: float,
    gwis_correlation_score: float,
    weights: Optional[dict[str, float]] = None,
) -> dict:
    """
    Build natural-fire evidence features for one event.
    """

    agricultural_signal = calculate_agricultural_burning_signal(
        agricultural_burning_score
    )

    burned_area_signal = calculate_burned_area_signal(
        burned_area_evidence_score
    )

    fire_spread_signal = calculate_fire_spread_signal(
        fire_spread_evidence_score
    )

    forest_fire_signal = calculate_forest_fire_signal(
        forest_fire_evidence_score
    )

    gwis_signal = calculate_gwis_correlation_signal(
        gwis_correlation_score
    )

    evidence_score = calculate_natural_fire_evidence_score(
        agricultural_burning_signal=agricultural_signal,
        burned_area_signal=burned_area_signal,
        fire_spread_signal=fire_spread_signal,
        forest_fire_signal=forest_fire_signal,
        gwis_correlation_signal=gwis_signal,
        weights=weights,
    )

    context = classify_natural_fire_context(
        evidence_score
    )

    return {
        "event_id": event_id,
        "agricultural_burning_signal": agricultural_signal,
        "burned_area_signal": burned_area_signal,
        "fire_spread_signal": fire_spread_signal,
        "forest_fire_signal": forest_fire_signal,
        "gwis_correlation_signal": gwis_signal,
        "natural_fire_evidence_score": evidence_score,
        "natural_fire_context": context,
    }


def add_natural_fire_context(
    events: pd.DataFrame,
    agricultural_column: str = "agricultural_burning_score",
    burned_area_column: str = "burned_area_evidence_score",
    fire_spread_column: str = "fire_spread_evidence_score",
    forest_fire_column: str = "forest_fire_evidence_score",
    gwis_column: str = "gwis_correlation_score",
) -> pd.DataFrame:
    """
    Add natural-fire evidence features to an event DataFrame.

    Required columns
    ----------------
    event_id
    agricultural_burning_score
    burned_area_evidence_score
    fire_spread_evidence_score
    forest_fire_evidence_score
    gwis_correlation_score
    """

    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame")

    required_columns = [
        "event_id",
        agricultural_column,
        burned_area_column,
        fire_spread_column,
        forest_fire_column,
        gwis_column,
    ]

    missing = [
        column
        for column in required_columns
        if column not in events.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    result = events.copy()

    feature_rows = []

    for _, row in result.iterrows():

        feature = build_natural_fire_features(
            event_id=row["event_id"],
            agricultural_burning_score=row[
                agricultural_column
            ],
            burned_area_evidence_score=row[
                burned_area_column
            ],
            fire_spread_evidence_score=row[
                fire_spread_column
            ],
            forest_fire_evidence_score=row[
                forest_fire_column
            ],
            gwis_correlation_score=row[
                gwis_column
            ],
        )

        feature_rows.append(feature)

    feature_df = pd.DataFrame(feature_rows)

    result = result.merge(
        feature_df,
        on="event_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_natural_fire"),
    )

    return result


# ---------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------

__all__ = [
    "calculate_agricultural_burning_signal",
    "calculate_burned_area_signal",
    "calculate_fire_spread_signal",
    "calculate_forest_fire_signal",
    "calculate_gwis_correlation_signal",
    "calculate_natural_fire_evidence_score",
    "classify_natural_fire_context",
    "build_natural_fire_features",
    "add_natural_fire_context",
]