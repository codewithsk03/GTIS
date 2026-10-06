"""
Thermo-Guard
Group 2 - Context Intelligence
Land Use

Thermal anomaly and land-use correlation features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


LAND_USE_TYPES = [
    "agricultural",
    "bare_land",
    "commercial",
    "forest_vegetation",
    "industrial",
    "mining",
    "urban_residential",
    "water",
]


LAND_USE_SCORE_COLUMNS = {
    "agricultural": "agricultural_context_score",
    "bare_land": "bare_land_context_score",
    "commercial": "commercial_context_score",
    "forest_vegetation": "forest_vegetation_context_score",
    "industrial": "industrial_land_context_score",
    "mining": "mining_land_context_score",
    "urban_residential": "urban_residential_context_score",
    "water": "water_context_score",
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


def calculate_thermal_intensity_normalized(
    events: pd.DataFrame,
    frp_column: str = "frp",
) -> pd.DataFrame:
    """
    Normalize FRP into a robust 0-1 thermal intensity score.

    Uses log1p transformation followed by min-max scaling.
    """

    result = events.copy()

    frp = _numeric(
        result,
        frp_column,
    ).clip(lower=0.0)

    transformed = np.log1p(frp)

    valid = transformed.dropna()

    if len(valid) == 0:
        score = pd.Series(
            0.0,
            index=result.index,
            dtype="float64",
        )

    else:
        minimum = float(valid.min())
        maximum = float(valid.max())

        if maximum == minimum:
            score = pd.Series(
                0.0,
                index=result.index,
                dtype="float64",
            )

        else:
            score = (
                (transformed - minimum)
                / (maximum - minimum)
            )

    result["thermal_intensity_normalized"] = (
        score
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    return result


def calculate_land_use_thermal_correlation(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate thermal-context interaction scores.

    Each score combines normalized thermal intensity with
    the corresponding land-use context score.
    """

    result = events.copy()

    thermal = _numeric(
        result,
        "thermal_intensity_normalized",
    ).fillna(0.0).clip(0.0, 1.0)

    for land_type, score_column in LAND_USE_SCORE_COLUMNS.items():

        land_score = _numeric(
            result,
            score_column,
        ).fillna(0.0).clip(0.0, 1.0)

        correlation_column = (
            f"{land_type}_thermal_correlation"
        )

        result[correlation_column] = (
            thermal * land_score
        ).clip(0.0, 1.0)

    return result


def identify_thermal_land_use_association(
    events: pd.DataFrame,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Identify the strongest thermal-land-use association."""

    result = events.copy()

    correlation_columns = [
        f"{land_type}_thermal_correlation"
        for land_type in LAND_USE_TYPES
        if f"{land_type}_thermal_correlation"
        in result.columns
    ]

    if not correlation_columns:
        result["dominant_thermal_land_use"] = "unknown"
        result["dominant_thermal_land_use_score"] = 0.0
        result["thermal_land_use_association"] = (
            "no_association"
        )
        return result

    correlations = result[
        correlation_columns
    ].apply(
        pd.to_numeric,
        errors="coerce",
    ).fillna(0.0)

    result["dominant_thermal_land_use_score"] = (
        correlations.max(axis=1)
        .clip(0.0, 1.0)
    )

    dominant_column = correlations.idxmax(axis=1)

    mapping = {
        "agricultural_thermal_correlation": "agricultural",
        "bare_land_thermal_correlation": "bare_land",
        "commercial_thermal_correlation": "commercial",
        "forest_vegetation_thermal_correlation":
            "forest_vegetation",
        "industrial_thermal_correlation": "industrial",
        "mining_thermal_correlation": "mining",
        "urban_residential_thermal_correlation":
            "urban_residential",
        "water_thermal_correlation": "water",
    }

    result["dominant_thermal_land_use"] = (
        dominant_column
        .map(mapping)
        .fillna("unknown")
    )

    result.loc[
        result["dominant_thermal_land_use_score"]
        < threshold,
        "dominant_thermal_land_use",
    ] = "weak_or_uncertain"

    result["thermal_land_use_association"] = np.select(
        [
            result["dominant_thermal_land_use_score"] < 0.20,
            result["dominant_thermal_land_use_score"] < 0.50,
            result["dominant_thermal_land_use_score"] < 0.75,
            result["dominant_thermal_land_use_score"] >= 0.75,
        ],
        [
            "no_association",
            "weak_association",
            "moderate_association",
            "strong_association",
        ],
        default="unknown",
    )

    return result


def calculate_industrial_vs_natural_signal(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare industrial context against natural/agricultural context.

    This is a contextual signal for downstream classification,
    not a final fire classification.
    """

    result = events.copy()

    industrial_components = []

    for column in [
        "industrial_land_context_score",
        "mining_land_context_score",
        "commercial_context_score",
    ]:
        if column in result.columns:
            industrial_components.append(
                _numeric(result, column)
                .fillna(0.0)
            )

    natural_components = []

    for column in [
        "agricultural_context_score",
        "forest_vegetation_context_score",
        "bare_land_context_score",
        "water_context_score",
    ]:
        if column in result.columns:
            natural_components.append(
                _numeric(result, column)
                .fillna(0.0)
            )

    if industrial_components:
        industrial_score = pd.concat(
            industrial_components,
            axis=1,
        ).max(axis=1)
    else:
        industrial_score = pd.Series(
            0.0,
            index=result.index,
        )

    if natural_components:
        natural_score = pd.concat(
            natural_components,
            axis=1,
        ).max(axis=1)
    else:
        natural_score = pd.Series(
            0.0,
            index=result.index,
        )

    result["industrial_context_signal"] = (
        industrial_score.clip(0.0, 1.0)
    )

    result["natural_context_signal"] = (
        natural_score.clip(0.0, 1.0)
    )

    result["industrial_vs_natural_ratio"] = (
        industrial_score
        / (natural_score + 1e-6)
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    result["industrial_context_advantage"] = (
        industrial_score - natural_score
    ).clip(-1.0, 1.0)

    result["industrial_context_dominant"] = (
        industrial_score > natural_score
    )

    return result


def build_thermal_landuse_correlation(
    events: pd.DataFrame,
    frp_column: str = "frp",
) -> pd.DataFrame:
    """Build complete thermal-land-use correlation features."""

    result = calculate_thermal_intensity_normalized(
        events,
        frp_column=frp_column,
    )

    result = calculate_land_use_thermal_correlation(
        result
    )

    result = identify_thermal_land_use_association(
        result
    )

    result = calculate_industrial_vs_natural_signal(
        result
    )

    return result


def thermal_landuse_correlation_summary(
    events: pd.DataFrame,
) -> dict:
    """Return thermal-land-use correlation statistics."""

    score = _numeric(
        events,
        "dominant_thermal_land_use_score",
    )

    industrial_advantage = _numeric(
        events,
        "industrial_context_advantage",
    )

    return {
        "event_count": int(len(events)),
        "mean_dominant_score": (
            float(score.mean())
            if score.notna().any()
            else np.nan
        ),
        "max_dominant_score": (
            float(score.max())
            if score.notna().any()
            else np.nan
        ),
        "industrial_dominant_events": int(
            events[
                "industrial_context_dominant"
            ].fillna(False).sum()
            if "industrial_context_dominant"
            in events.columns
            else 0
        ),
        "mean_industrial_advantage": (
            float(industrial_advantage.mean())
            if industrial_advantage.notna().any()
            else np.nan
        ),
        "dominant_land_use": (
            events[
                "dominant_thermal_land_use"
            ]
            .value_counts()
            .to_dict()
            if "dominant_thermal_land_use"
            in events.columns
            else {}
        ),
    }