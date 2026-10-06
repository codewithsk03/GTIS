"""
Land-use feature engineering for Group 2 Context Intelligence.

Converts land-use context into normalized event-level features
for downstream industrial-fire classification.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


LAND_USE_CLASSES = {
    "industrial",
    "mining",
    "agricultural",
    "forest",
    "vegetation",
    "urban",
    "residential",
    "commercial",
    "bare",
    "water",
    "unknown",
}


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


def _to_numeric(series: pd.Series) -> pd.Series:
    """Safely convert a Series to numeric."""
    return pd.to_numeric(series, errors="coerce")


def _normalise_land_use(value) -> str:
    """Normalize land-use labels into canonical classes."""
    if pd.isna(value):
        return "unknown"

    value = str(value).strip().lower()

    aliases = {
        "industrial_area": "industrial",
        "industrial_zone": "industrial",
        "industry": "industrial",
        "industrial_land": "industrial",

        "mine": "mining",
        "mining_area": "mining",
        "mining_land": "mining",

        "crop": "agricultural",
        "cropland": "agricultural",
        "agriculture": "agricultural",
        "farmland": "agricultural",
        "agricultural_land": "agricultural",

        "forest_land": "forest",
        "forest_area": "forest",
        "woodland": "forest",

        "vegetated": "vegetation",
        "vegetation_land": "vegetation",

        "urban_area": "urban",
        "urban_land": "urban",

        "residential_area": "residential",
        "residential_land": "residential",

        "commercial_area": "commercial",
        "commercial_land": "commercial",

        "bare_land": "bare",
        "barren": "bare",
        "barren_land": "bare",

        "water_body": "water",
        "waterbody": "water",
        "water_bodies": "water",
    }

    normalized = aliases.get(value, value)

    if normalized not in LAND_USE_CLASSES:
        return "unknown"

    return normalized


def normalize_land_use(
    df: pd.DataFrame,
    land_use_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    Normalize the primary land-use class.

    Returns a copy with:
        land_use_class
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    result = df.copy()

    if land_use_column is None:
        candidates = [
            "land_use_class",
            "landuse_class",
            "land_use",
            "landuse",
            "dominant_land_use",
            "land_cover",
            "landcover",
        ]

        for column in candidates:
            if column in result.columns:
                land_use_column = column
                break

    if land_use_column is None:
        result["land_use_class"] = "unknown"
    else:
        result["land_use_class"] = (
            result[land_use_column].map(_normalise_land_use)
        )

    return result


def build_landuse_features(
    df: pd.DataFrame,
    industrial_threshold: float = 0.30,
    natural_threshold: float = 0.30,
) -> pd.DataFrame:
    """
    Build event-level land-use features.

    Expected optional inputs include:
        event_id
        land_use_class
        industrial_fraction
        mining_fraction
        agricultural_fraction
        forest_fraction
        vegetation_fraction
        urban_fraction
        residential_fraction
        commercial_fraction
        bare_fraction
        water_fraction
        thermal_landuse_correlation
        land_use_confidence

    The function is deliberately tolerant of missing optional
    columns so it can consume outputs from different Group 2
    land-use modules.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    result = normalize_land_use(df)

    # ------------------------------------------------------------------
    # Canonical land-use fractions
    # ------------------------------------------------------------------

    fraction_candidates = {
        "industrial_fraction": [
            "industrial_fraction",
            "industrial_pct",
            "industrial_percentage",
        ],
        "mining_fraction": [
            "mining_fraction",
            "mining_pct",
            "mining_percentage",
        ],
        "agricultural_fraction": [
            "agricultural_fraction",
            "agriculture_fraction",
            "agricultural_pct",
        ],
        "forest_fraction": [
            "forest_fraction",
            "forest_pct",
        ],
        "vegetation_fraction": [
            "vegetation_fraction",
            "vegetation_pct",
        ],
        "urban_fraction": [
            "urban_fraction",
            "urban_pct",
        ],
        "residential_fraction": [
            "residential_fraction",
            "residential_pct",
        ],
        "commercial_fraction": [
            "commercial_fraction",
            "commercial_pct",
        ],
        "bare_fraction": [
            "bare_fraction",
            "bare_land_fraction",
            "bare_pct",
        ],
        "water_fraction": [
            "water_fraction",
            "water_pct",
        ],
    }

    for output_column, candidates in fraction_candidates.items():
        series = _first_existing(result, candidates, default=0.0)
        series = _to_numeric(series).fillna(0.0)

        # Accept both 0–1 fractions and 0–100 percentages.
        if series.max(skipna=True) > 1.0:
            series = series / 100.0

        result[output_column] = series.clip(0.0, 1.0)

    # ------------------------------------------------------------------
    # Dominant land-use class
    # ------------------------------------------------------------------

    result["dominant_land_use"] = result["land_use_class"]

    # If no explicit class is available, derive it from fractions.
    fraction_columns = list(fraction_candidates.keys())

    unknown_mask = result["dominant_land_use"].eq("unknown")

    if fraction_columns:
        fraction_matrix = result[fraction_columns]

        dominant_columns = fraction_matrix.idxmax(axis=1)

        fraction_to_class = {
            "industrial_fraction": "industrial",
            "mining_fraction": "mining",
            "agricultural_fraction": "agricultural",
            "forest_fraction": "forest",
            "vegetation_fraction": "vegetation",
            "urban_fraction": "urban",
            "residential_fraction": "residential",
            "commercial_fraction": "commercial",
            "bare_fraction": "bare",
            "water_fraction": "water",
        }

        derived_class = dominant_columns.map(fraction_to_class)
        result.loc[unknown_mask, "dominant_land_use"] = derived_class[
            unknown_mask
        ].fillna("unknown")

    # ------------------------------------------------------------------
    # Industrial / natural context
    # ------------------------------------------------------------------

    result["industrial_land_use_signal"] = (
        result["industrial_fraction"]
        + 0.5 * result["mining_fraction"]
        + 0.25 * result["commercial_fraction"]
    ).clip(0.0, 1.0)

    result["natural_land_use_signal"] = (
        result["forest_fraction"]
        + result["vegetation_fraction"]
    ).clip(0.0, 1.0)

    result["agricultural_land_use_signal"] = (
        result["agricultural_fraction"]
    ).clip(0.0, 1.0)

    result["urban_land_use_signal"] = (
        result["urban_fraction"]
        + result["residential_fraction"]
        + result["commercial_fraction"]
    ).clip(0.0, 1.0)

    # ------------------------------------------------------------------
    # Land-use indicators
    # ------------------------------------------------------------------

    result["is_industrial_land"] = (
        result["dominant_land_use"].isin(
            ["industrial", "mining", "commercial"]
        )
        | (result["industrial_fraction"] >= industrial_threshold)
        | (result["mining_fraction"] >= industrial_threshold)
    )

    result["is_natural_land"] = (
        result["dominant_land_use"].isin(
            ["forest", "vegetation"]
        )
        | (result["natural_land_use_signal"] >= natural_threshold)
    )

    result["is_agricultural_land"] = (
        result["dominant_land_use"].eq("agricultural")
        | (result["agricultural_fraction"] >= industrial_threshold)
    )

    result["is_urban_or_residential"] = (
        result["dominant_land_use"].isin(
            ["urban", "residential", "commercial"]
        )
    )

    result["is_water_body"] = (
        result["dominant_land_use"].eq("water")
        | (result["water_fraction"] >= 0.50)
    )

    # ------------------------------------------------------------------
    # Thermal-land-use correlation
    # ------------------------------------------------------------------

    correlation = _first_existing(
        result,
        [
            "thermal_landuse_correlation",
            "thermal_land_use_correlation",
            "landuse_thermal_correlation",
        ],
        default=np.nan,
    )

    result["thermal_landuse_correlation"] = _to_numeric(correlation)

    result["thermal_landuse_correlation_available"] = (
        result["thermal_landuse_correlation"].notna()
    )

    # ------------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------------

    confidence = _first_existing(
        result,
        [
            "land_use_confidence",
            "landuse_confidence",
            "classification_confidence",
        ],
        default=np.nan,
    )

    confidence = _to_numeric(confidence)

    # Convert percentage confidence to 0–1.
    confidence_max = confidence.max(skipna=True)

    if pd.notna(confidence_max) and confidence_max > 1.0:
        confidence = confidence / 100.0

    result["land_use_confidence"] = confidence.clip(0.0, 1.0)

    # ------------------------------------------------------------------
    # Context score
    # ------------------------------------------------------------------

    # Positive industrial context, negative natural/agricultural context.
    result["land_use_context_score"] = (
        0.55 * result["industrial_land_use_signal"]
        - 0.30 * result["natural_land_use_signal"]
        - 0.20 * result["agricultural_land_use_signal"]
        + 0.10 * result["urban_land_use_signal"]
    )

    result["land_use_context_score"] = (
        result["land_use_context_score"]
        .clip(-1.0, 1.0)
    )

    # ------------------------------------------------------------------
    # Quality / availability indicators
    # ------------------------------------------------------------------

    fraction_sum = result[fraction_columns].sum(axis=1)

    result["land_use_fraction_coverage"] = fraction_sum.clip(0.0, 1.0)

    result["land_use_data_available"] = (
        result["dominant_land_use"].ne("unknown")
        | result["land_use_fraction_coverage"].gt(0)
        | result["thermal_landuse_correlation_available"]
    )

    # ------------------------------------------------------------------
    # Stable feature set for Group 3
    # ------------------------------------------------------------------

    feature_columns = [
        "event_id",
        "land_use_class",
        "dominant_land_use",
        "industrial_fraction",
        "mining_fraction",
        "agricultural_fraction",
        "forest_fraction",
        "vegetation_fraction",
        "urban_fraction",
        "residential_fraction",
        "commercial_fraction",
        "bare_fraction",
        "water_fraction",
        "industrial_land_use_signal",
        "natural_land_use_signal",
        "agricultural_land_use_signal",
        "urban_land_use_signal",
        "is_industrial_land",
        "is_natural_land",
        "is_agricultural_land",
        "is_urban_or_residential",
        "is_water_body",
        "thermal_landuse_correlation",
        "thermal_landuse_correlation_available",
        "land_use_confidence",
        "land_use_context_score",
        "land_use_fraction_coverage",
        "land_use_data_available",
    ]

    feature_columns = [
        column for column in feature_columns
        if column in result.columns
    ]

    return result[feature_columns].copy()


def build_landuse_feature_summary(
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
        "industrial_events": int(
            df["is_industrial_land"].sum()
        ) if "is_industrial_land" in df.columns else None,
        "natural_events": int(
            df["is_natural_land"].sum()
        ) if "is_natural_land" in df.columns else None,
        "agricultural_events": int(
            df["is_agricultural_land"].sum()
        ) if "is_agricultural_land" in df.columns else None,
        "water_events": int(
            df["is_water_body"].sum()
        ) if "is_water_body" in df.columns else None,
        "mean_context_score": (
            float(df["land_use_context_score"].mean())
            if "land_use_context_score" in df.columns
            else None
        ),
        "data_available": int(
            df["land_use_data_available"].sum()
        ) if "land_use_data_available" in df.columns else None,
    }


__all__ = [
    "LAND_USE_CLASSES",
    "normalize_land_use",
    "build_landuse_features",
    "build_landuse_feature_summary",
]