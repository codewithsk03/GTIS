"""
Thermo-Guard
Group 2 - Context Intelligence
Pipelines

Land-use context processing pipeline.

This pipeline combines:
    - Agricultural land
    - Bare land
    - Commercial land
    - Forest / vegetation
    - Industrial land
    - Mining land
    - Urban / residential land
    - Water bodies
    - Land-use overlay
    - Thermal-land-use correlation
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from backend.group2_context_intelligence.land_use.agricultural_land import (
    build_agricultural_land_features,
)

from backend.group2_context_intelligence.land_use.bare_land import (
    build_bare_land_features,
)

from backend.group2_context_intelligence.land_use.commercial_land import (
    build_commercial_land_features,
)

from backend.group2_context_intelligence.land_use.forest_vegetation import (
    build_forest_vegetation_features,
)

from backend.group2_context_intelligence.land_use.industrial_land import (
    build_industrial_land_features,
)

from backend.group2_context_intelligence.land_use.mining_land import (
    build_mining_land_features,
)

from backend.group2_context_intelligence.land_use.urban_residential import (
    build_urban_residential_features,
)

from backend.group2_context_intelligence.land_use.water_bodies import (
    build_water_body_features,
)

from backend.group2_context_intelligence.land_use.land_use_overlay import (
    build_land_use_overlay,
)

from backend.group2_context_intelligence.land_use.thermal_landuse_correlation import (
    build_thermal_landuse_correlation,
)


# ---------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------

LAND_USE_PROCESSORS: dict[str, Callable] = {
    "agricultural": build_agricultural_land_features,
    "bare_land": build_bare_land_features,
    "commercial": build_commercial_land_features,
    "forest_vegetation": build_forest_vegetation_features,
    "industrial": build_industrial_land_features,
    "mining": build_mining_land_features,
    "urban_residential": build_urban_residential_features,
    "water": build_water_body_features,
}


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_landuse_input(
    events: pd.DataFrame,
) -> None:
    """Validate the basic event dataframe."""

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
            "event_id must be unique for the land-use pipeline"
        )


# ---------------------------------------------------------------------
# Individual land-use processing
# ---------------------------------------------------------------------

def process_landuse_layers(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Process all available land-use context layers.

    Missing optional percentage/distance columns are handled
    by the individual modules.
    """

    result = events.copy()

    for layer_name, processor in LAND_USE_PROCESSORS.items():
        try:
            result = processor(result)

        except Exception as exc:
            raise RuntimeError(
                f"Land-use layer '{layer_name}' failed: {exc}"
            ) from exc

    return result


# ---------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------

def process_landuse_overlay(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Create the combined land-use overlay."""

    return build_land_use_overlay(events)


# ---------------------------------------------------------------------
# Thermal correlation
# ---------------------------------------------------------------------

def process_thermal_landuse_correlation(
    events: pd.DataFrame,
    frp_column: str = "frp",
) -> pd.DataFrame:
    """Create thermal versus land-use contextual features."""

    return build_thermal_landuse_correlation(
        events,
        frp_column=frp_column,
    )


# ---------------------------------------------------------------------
# Complete pipeline
# ---------------------------------------------------------------------

def run_landuse_pipeline(
    events: pd.DataFrame,
    frp_column: str = "frp",
) -> pd.DataFrame:
    """
    Execute the complete land-use context pipeline.

    Flow:
        Input events
            ↓
        Individual land-use layers
            ↓
        Land-use overlay
            ↓
        Thermal-land-use correlation
            ↓
        Group 2 land-use output
    """

    validate_landuse_input(events)

    result = process_landuse_layers(events)

    result = process_landuse_overlay(result)

    result = process_thermal_landuse_correlation(
        result,
        frp_column=frp_column,
    )

    return result


# ---------------------------------------------------------------------
# Pipeline validation
# ---------------------------------------------------------------------

def validate_landuse_output(
    events: pd.DataFrame,
) -> dict:
    """Validate final land-use pipeline output."""

    required_columns = [
        "event_id",
        "dominant_land_use_type",
        "overall_land_use_context_score",
        "thermal_intensity_normalized",
        "dominant_thermal_land_use",
        "industrial_context_signal",
        "natural_context_signal",
        "industrial_context_advantage",
        "industrial_context_dominant",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in events.columns
    ]

    score_valid = False

    if "overall_land_use_context_score" in events.columns:
        score_valid = events[
            "overall_land_use_context_score"
        ].between(0.0, 1.0).all()

    thermal_valid = False

    if "thermal_intensity_normalized" in events.columns:
        thermal_valid = events[
            "thermal_intensity_normalized"
        ].between(0.0, 1.0).all()

    return {
        "valid": (
            len(missing_columns) == 0
            and events["event_id"].is_unique
            and score_valid
            and thermal_valid
        ),
        "event_count": int(len(events)),
        "missing_columns": missing_columns,
        "unique_event_ids": bool(
            events["event_id"].is_unique
        ),
        "land_use_score_valid": bool(score_valid),
        "thermal_score_valid": bool(thermal_valid),
    }


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def landuse_pipeline_summary(
    events: pd.DataFrame,
) -> dict:
    """Return final land-use pipeline statistics."""

    summary = {
        "event_count": int(len(events)),
    }

    if "dominant_land_use_type" in events.columns:
        summary["dominant_land_use"] = (
            events["dominant_land_use_type"]
            .value_counts()
            .to_dict()
        )

    if "overall_land_use_context_score" in events.columns:
        summary["mean_land_use_context_score"] = float(
            events[
                "overall_land_use_context_score"
            ].mean()
        )

    if "dominant_thermal_land_use" in events.columns:
        summary["dominant_thermal_land_use"] = (
            events["dominant_thermal_land_use"]
            .value_counts()
            .to_dict()
        )

    if "industrial_context_dominant" in events.columns:
        summary["industrial_dominant_events"] = int(
            events[
                "industrial_context_dominant"
            ].sum()
        )

    if "industrial_context_advantage" in events.columns:
        summary["mean_industrial_advantage"] = float(
            events[
                "industrial_context_advantage"
            ].mean()
        )

    return summary