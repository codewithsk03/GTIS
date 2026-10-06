"""
Wildfire feature engineering for Group 2 Context Intelligence.

Converts forest-fire, agricultural-burning, burned-area,
fire-spread and GWIS context into normalized event-level
features for downstream industrial-fire classification.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _first_existing(
    df: pd.DataFrame,
    candidates: Iterable[str],
    default=np.nan,
) -> pd.Series:
    """Return the first available column from candidates."""
    for column in candidates:
        if column in df.columns:
            return df[column]
    return pd.Series(default, index=df.index)


def _numeric(
    series: pd.Series,
    default: float = np.nan,
) -> pd.Series:
    """Safely convert a Series to numeric."""
    result = pd.to_numeric(series, errors="coerce")

    if pd.isna(default):
        return result

    return result.fillna(default)


def _normalize_0_1(series: pd.Series) -> pd.Series:
    """Clip a numeric Series to [0, 1]."""
    return pd.to_numeric(series, errors="coerce").clip(0.0, 1.0)


def _normalize_probability(
    series: pd.Series,
) -> pd.Series:
    """Normalize probability values represented as 0-1 or 0-100."""
    result = pd.to_numeric(series, errors="coerce")

    maximum = result.max(skipna=True)

    if pd.notna(maximum) and maximum > 1.0:
        result = result / 100.0

    return result.clip(0.0, 1.0)


def build_wildfire_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build event-level wildfire/natural-fire features.

    Supported optional inputs include:

        event_id

        forest_fire_evidence
        forest_fire_score
        natural_fire_probability

        agricultural_burning
        agricultural_burning_score

        burned_area
        burned_area_score

        fire_spread
        fire_spread_score

        gwis_correlation
        gwis_fire_score

        post_fire_verification
        post_fire_score

    Missing optional inputs are handled safely.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    result = df.copy()

    # ------------------------------------------------------------------
    # Forest / vegetation fire evidence
    # ------------------------------------------------------------------

    forest_fire = _first_existing(
        result,
        [
            "forest_fire_evidence",
            "forest_fire_score",
            "forest_fire_probability",
            "forest_fire_signal",
        ],
    )

    result["forest_fire_evidence"] = _normalize_probability(
        forest_fire
    )

    result["forest_fire_evidence_available"] = (
        result["forest_fire_evidence"].notna()
    )

    # ------------------------------------------------------------------
    # Natural fire probability
    # ------------------------------------------------------------------

    natural_probability = _first_existing(
        result,
        [
            "natural_fire_probability",
            "natural_fire_prob",
            "wildfire_probability",
            "natural_fire_score",
        ],
    )

    result["natural_fire_probability"] = _normalize_probability(
        natural_probability
    )

    result["natural_fire_probability_available"] = (
        result["natural_fire_probability"].notna()
    )

    # ------------------------------------------------------------------
    # Agricultural burning
    # ------------------------------------------------------------------

    agricultural_burning = _first_existing(
        result,
        [
            "agricultural_burning_score",
            "agricultural_burning",
            "crop_burning_score",
            "crop_residue_burning_score",
        ],
    )

    result["agricultural_burning_score"] = _normalize_probability(
        agricultural_burning
    )

    result["agricultural_burning_available"] = (
        result["agricultural_burning_score"].notna()
    )

    # ------------------------------------------------------------------
    # Burned-area evidence
    # ------------------------------------------------------------------

    burned_area = _first_existing(
        result,
        [
            "burned_area_score",
            "burned_area",
            "burned_area_probability",
            "post_fire_burned_area",
        ],
    )

    burned_area_numeric = _numeric(burned_area)

    # If the input is already a probability/score, retain it.
    # If it represents area, transform it into a saturating signal.
    if burned_area_numeric.notna().any():
        area_max = burned_area_numeric.max(skipna=True)

        if pd.notna(area_max) and area_max <= 1.0:
            result["burned_area_signal"] = (
                burned_area_numeric.clip(0.0, 1.0)
            )
        else:
            result["burned_area_signal"] = (
                1.0 - np.exp(-burned_area_numeric.clip(lower=0.0) / 10.0)
            )
    else:
        result["burned_area_signal"] = np.nan

    result["burned_area_available"] = (
        result["burned_area_signal"].notna()
    )

    # ------------------------------------------------------------------
    # Fire spread evidence
    # ------------------------------------------------------------------

    fire_spread = _first_existing(
        result,
        [
            "fire_spread_score",
            "fire_spread",
            "spread_probability",
            "fire_spread_signal",
        ],
    )

    result["fire_spread_signal"] = _normalize_probability(
        fire_spread
    )

    result["fire_spread_available"] = (
        result["fire_spread_signal"].notna()
    )

    # ------------------------------------------------------------------
    # GWIS correlation
    # ------------------------------------------------------------------

    gwis = _first_existing(
        result,
        [
            "gwis_correlation",
            "gwis_fire_score",
            "gwis_correlation_score",
            "gwis_signal",
        ],
    )

    result["gwis_correlation"] = _normalize_probability(gwis)

    result["gwis_correlation_available"] = (
        result["gwis_correlation"].notna()
    )

    # ------------------------------------------------------------------
    # Post-fire verification
    # ------------------------------------------------------------------

    post_fire = _first_existing(
        result,
        [
            "post_fire_verification",
            "post_fire_score",
            "post_fire_probability",
            "post_fire_signal",
        ],
    )

    result["post_fire_verification_score"] = _normalize_probability(
        post_fire
    )

    result["post_fire_verification_available"] = (
        result["post_fire_verification_score"].notna()
    )

    # ------------------------------------------------------------------
    # Aggregate natural-fire evidence
    # ------------------------------------------------------------------

    evidence_columns = [
        "forest_fire_evidence",
        "natural_fire_probability",
        "agricultural_burning_score",
        "burned_area_signal",
        "fire_spread_signal",
        "gwis_correlation",
        "post_fire_verification_score",
    ]

    evidence_matrix = result[evidence_columns]

    result["wildfire_evidence_count"] = (
        evidence_matrix.notna().sum(axis=1)
    )

    result["wildfire_evidence_score"] = (
        evidence_matrix.mean(axis=1, skipna=True)
    )

    result.loc[
        result["wildfire_evidence_count"] == 0,
        "wildfire_evidence_score",
    ] = np.nan

    result["wildfire_evidence_score"] = (
        result["wildfire_evidence_score"].clip(0.0, 1.0)
    )

    # ------------------------------------------------------------------
    # Strong natural-fire indicators
    # ------------------------------------------------------------------

    result["strong_forest_fire_signal"] = (
        result["forest_fire_evidence"].fillna(0.0) >= 0.70
    )

    result["strong_agricultural_burning_signal"] = (
        result["agricultural_burning_score"].fillna(0.0) >= 0.70
    )

    result["strong_natural_fire_signal"] = (
        result["natural_fire_probability"].fillna(0.0) >= 0.70
    )

    # ------------------------------------------------------------------
    # Wildfire / natural-fire context classification
    # ------------------------------------------------------------------

    result["wildfire_context_class"] = np.select(
        [
            result["wildfire_evidence_score"] >= 0.75,
            result["wildfire_evidence_score"] >= 0.50,
            result["wildfire_evidence_score"] >= 0.25,
        ],
        [
            "strong_natural_fire_context",
            "moderate_natural_fire_context",
            "weak_natural_fire_context",
        ],
        default="minimal_natural_fire_context",
    )

    # ------------------------------------------------------------------
    # Industrial-vs-natural contextual signal
    # ------------------------------------------------------------------

    # This does NOT classify the final event as industrial.
    # It only represents the absence/presence of natural-fire evidence.
    result["natural_fire_exclusion_signal"] = (
        1.0 - result["wildfire_evidence_score"].fillna(0.0)
    ).clip(0.0, 1.0)

    result["wildfire_context_confidence"] = (
        result["wildfire_evidence_count"] / len(evidence_columns)
    ).clip(0.0, 1.0)

    # ------------------------------------------------------------------
    # Data availability
    # ------------------------------------------------------------------

    result["wildfire_data_available"] = (
        result["wildfire_evidence_count"] > 0
    )

    # ------------------------------------------------------------------
    # Stable Group 3 feature set
    # ------------------------------------------------------------------

    feature_columns = [
        "event_id",

        "forest_fire_evidence",
        "forest_fire_evidence_available",

        "natural_fire_probability",
        "natural_fire_probability_available",

        "agricultural_burning_score",
        "agricultural_burning_available",

        "burned_area_signal",
        "burned_area_available",

        "fire_spread_signal",
        "fire_spread_available",

        "gwis_correlation",
        "gwis_correlation_available",

        "post_fire_verification_score",
        "post_fire_verification_available",

        "wildfire_evidence_count",
        "wildfire_evidence_score",

        "strong_forest_fire_signal",
        "strong_agricultural_burning_signal",
        "strong_natural_fire_signal",

        "wildfire_context_class",
        "natural_fire_exclusion_signal",
        "wildfire_context_confidence",
        "wildfire_data_available",
    ]

    feature_columns = [
        column
        for column in feature_columns
        if column in result.columns
    ]

    return result[feature_columns].copy()


def build_wildfire_feature_summary(
    df: pd.DataFrame,
) -> dict:
    """Return a compact validation summary."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    return {
        "rows": int(len(df)),
        "unique_events": (
            int(df["event_id"].nunique())
            if "event_id" in df.columns
            else None
        ),
        "wildfire_data_available": (
            int(df["wildfire_data_available"].sum())
            if "wildfire_data_available" in df.columns
            else None
        ),
        "mean_wildfire_evidence_score": (
            float(df["wildfire_evidence_score"].mean())
            if "wildfire_evidence_score" in df.columns
            else None
        ),
        "strong_natural_fire_events": (
            int(df["strong_natural_fire_signal"].sum())
            if "strong_natural_fire_signal" in df.columns
            else None
        ),
        "strong_agricultural_burning_events": (
            int(df["strong_agricultural_burning_signal"].sum())
            if "strong_agricultural_burning_signal" in df.columns
            else None
        ),
    }


__all__ = [
    "build_wildfire_features",
    "build_wildfire_feature_summary",
]