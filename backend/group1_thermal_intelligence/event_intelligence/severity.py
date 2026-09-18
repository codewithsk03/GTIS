import pandas as pd
import numpy as np


def calculate_event_severity(
    event_intensity: pd.DataFrame,
    spatial_extent: pd.DataFrame,
    spatial_expansion: pd.DataFrame,
    movement: pd.DataFrame,
) -> pd.DataFrame:

    required_intensity = [
        "event_id",
        "mean_frp",
        "max_frp",
        "frp_variation_ratio",
    ]

    required_extent = [
        "event_id",
        "spatial_cell_count",
        "spatial_diameter_km",
        "spatial_footprint_km2",
    ]

    required_expansion = [
        "event_id",
        "total_unique_spatial_cells",
        "expansion_detected",
        "expansion_rate_cells_per_window",
    ]

    required_movement = [
        "event_id",
        "total_displacement_km",
        "movement_detected",
    ]

    missing_intensity = [
        c for c in required_intensity
        if c not in event_intensity.columns
    ]

    missing_extent = [
        c for c in required_extent
        if c not in spatial_extent.columns
    ]

    missing_expansion = [
        c for c in required_expansion
        if c not in spatial_expansion.columns
    ]

    missing_movement = [
        c for c in required_movement
        if c not in movement.columns
    ]

    if missing_intensity:
        raise ValueError(
            f"Missing intensity columns: {missing_intensity}"
        )

    if missing_extent:
        raise ValueError(
            f"Missing extent columns: {missing_extent}"
        )

    if missing_expansion:
        raise ValueError(
            f"Missing expansion columns: {missing_expansion}"
        )

    if missing_movement:
        raise ValueError(
            f"Missing movement columns: {missing_movement}"
        )

    # --------------------------------------------------
    # Select only required columns
    # --------------------------------------------------

    intensity = event_intensity[required_intensity].copy()

    extent = spatial_extent[required_extent].copy()

    expansion = spatial_expansion[required_expansion].copy()

    movement_data = movement[required_movement].copy()

    # --------------------------------------------------
    # Merge event-level features
    # --------------------------------------------------

    result = intensity.merge(
        extent,
        on="event_id",
        how="left",
        sort=False,
    )

    result = result.merge(
        expansion,
        on="event_id",
        how="left",
        sort=False,
    )

    result = result.merge(
        movement_data,
        on="event_id",
        how="left",
        sort=False,
    )

    # --------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------

    numeric_columns = [
        "mean_frp",
        "max_frp",
        "frp_variation_ratio",
        "spatial_cell_count",
        "spatial_diameter_km",
        "spatial_footprint_km2",
        "total_unique_spatial_cells",
        "expansion_rate_cells_per_window",
        "total_displacement_km",
    ]

    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    # --------------------------------------------------
    # Missing-value handling
    # --------------------------------------------------

    result[numeric_columns] = result[numeric_columns].fillna(0)

    result["expansion_detected"] = (
        result["expansion_detected"]
        .fillna(False)
        .astype(bool)
    )

    result["movement_detected"] = (
        result["movement_detected"]
        .fillna(False)
        .astype(bool)
    )

    # --------------------------------------------------
    # 1. Thermal intensity component
    # --------------------------------------------------

    # Log transformation reduces the effect of extreme FRP.
    result["severity_intensity_component"] = np.log1p(
        result["max_frp"]
    )

    # --------------------------------------------------
    # 2. FRP variation component
    # --------------------------------------------------

    result["severity_variation_component"] = np.log1p(
        result["frp_variation_ratio"].clip(lower=0)
    )

    # --------------------------------------------------
    # 3. Spatial extent component
    # --------------------------------------------------

    result["severity_spatial_component"] = np.log1p(
        result["spatial_diameter_km"].clip(lower=0)
    )

    # --------------------------------------------------
    # 4. Spatial expansion component
    # --------------------------------------------------

    result["severity_expansion_component"] = np.log1p(
        result["expansion_rate_cells_per_window"].clip(lower=0)
    )

    # --------------------------------------------------
    # 5. Movement component
    # --------------------------------------------------

    result["severity_movement_component"] = np.log1p(
        result["total_displacement_km"].clip(lower=0)
    )

    # --------------------------------------------------
    # Normalize components using percentile caps
    # --------------------------------------------------

    def percentile_normalize(series):
        upper = series.quantile(0.95)

        if pd.isna(upper) or upper <= 0:
            return pd.Series(
                np.zeros(len(series)),
                index=series.index,
            )

        return (series / upper).clip(0, 1)

    result["intensity_score"] = percentile_normalize(
        result["severity_intensity_component"]
    )

    result["variation_score"] = percentile_normalize(
        result["severity_variation_component"]
    )

    result["spatial_score"] = percentile_normalize(
        result["severity_spatial_component"]
    )

    result["expansion_score"] = percentile_normalize(
        result["severity_expansion_component"]
    )

    result["movement_score"] = percentile_normalize(
        result["severity_movement_component"]
    )

    # --------------------------------------------------
    # Weighted severity score
    # --------------------------------------------------

    result["severity_score"] = (
        0.40 * result["intensity_score"]
        + 0.20 * result["variation_score"]
        + 0.15 * result["spatial_score"]
        + 0.15 * result["expansion_score"]
        + 0.10 * result["movement_score"]
    )

    # Convert to 0–100
    result["severity_score"] = (
        result["severity_score"] * 100
    ).clip(0, 100)

    # --------------------------------------------------
    # Severity category
    # --------------------------------------------------

    result["severity_category"] = np.select(
        [
            result["severity_score"] < 20,
            result["severity_score"] < 40,
            result["severity_score"] < 60,
            result["severity_score"] < 80,
            result["severity_score"] >= 80,
        ],
        [
            "very_low",
            "low",
            "moderate",
            "high",
            "very_high",
        ],
        default="unknown",
    )

    return result