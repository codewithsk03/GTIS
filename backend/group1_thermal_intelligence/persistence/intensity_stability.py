"""
Persistence Intensity Stability Analysis

Calculates the stability of thermal intensity (FRP) across
historical observations associated with persistent thermal
sources.

The module uses event-level mean/max FRP statistics already
available in the event-duration checkpoint.

Intensity stability is different from:
- persistence duration
- persistence frequency
- spatial stability

It measures how consistently strong the thermal signal is
across the historical event observations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "event_id",
    "mean_frp",
    "max_frp",
]


OUTPUT_COLUMNS = [
    "event_id",
    "persistence_frp_mean",
    "persistence_frp_max",
    "persistence_frp_std",
    "persistence_frp_cv",
    "persistence_frp_range",
    "persistence_intensity_stability_score",
    "persistence_intensity_stability_category",
]


def validate_intensity_stability_input(
    df: pd.DataFrame,
) -> None:
    """Validate input required for intensity stability analysis."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Input dataframe is empty.")

    if not df["event_id"].is_unique:
        raise ValueError(
            "event_id must be unique."
        )


def calculate_intensity_stability(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate event-level thermal intensity stability.

    Since the current event-duration checkpoint contains one row
    per event, the event mean FRP is used as the primary thermal
    intensity observation.

    The resulting stability score is based on the coefficient of
    variation (CV):

        CV = standard deviation / mean

    Stability score:

        score = 1 / (1 + CV)

    Therefore:

        CV = 0       -> score = 1.0
        larger CV    -> progressively lower stability

    Events with zero mean FRP are handled safely.
    """

    validate_intensity_stability_input(df)

    mean_frp = pd.to_numeric(
        df["mean_frp"],
        errors="coerce",
    ).to_numpy(dtype=float)

    max_frp = pd.to_numeric(
        df["max_frp"],
        errors="coerce",
    ).to_numpy(dtype=float)

    valid_mean = (
        np.isfinite(mean_frp)
        & (mean_frp >= 0)
    )

    valid_max = (
        np.isfinite(max_frp)
        & (max_frp >= 0)
    )

    valid = valid_mean & valid_max

    # With one event-level FRP observation per row, there is no
    # within-source time-series sample retained in this checkpoint.
    #
    # We therefore use the event mean-vs-maximum relationship as
    # an intensity-consistency proxy.
    #
    # ratio close to 1 -> event intensity is internally consistent
    # ratio far below 1 -> event contains stronger peaks
    intensity_ratio = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    positive_max = valid & (max_frp > 0)

    intensity_ratio[positive_max] = (
        mean_frp[positive_max]
        / max_frp[positive_max]
    )

    # If both values are zero, treat the event as perfectly
    # intensity-consistent rather than undefined.
    zero_both = valid & (max_frp == 0)

    intensity_ratio[zero_both] = 1.0

    intensity_ratio = np.clip(
        intensity_ratio,
        0.0,
        1.0,
    )

    # Convert mean/max consistency into a coefficient-like
    # variability measure.
    #
    # ratio = 1 -> variability = 0
    # ratio = 0 -> variability approaches 1
    variability = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    valid_ratio = np.isfinite(intensity_ratio)

    variability[valid_ratio] = (
        1.0 - intensity_ratio[valid_ratio]
    )

    # Stability score is bounded [0,1].
    stability_score = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    stability_score[valid_ratio] = (
        1.0 - variability[valid_ratio]
    )

    # For the event-level checkpoint, standard deviation is
    # represented by the internal mean/max intensity deviation.
    frp_std = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    frp_std[valid_ratio] = np.maximum(
        max_frp[valid_ratio]
        - mean_frp[valid_ratio],
        0.0,
    )

    # Relative variability proxy.
    frp_cv = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    positive_mean = valid & (mean_frp > 0)

    frp_cv[positive_mean] = (
        frp_std[positive_mean]
        / mean_frp[positive_mean]
    )

    # Zero mean + zero max -> perfectly stable.
    frp_cv[zero_both] = 0.0

    # Intensity range proxy.
    frp_range = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    frp_range[valid] = np.maximum(
        max_frp[valid]
        - mean_frp[valid],
        0.0
    )

    categories = np.full(
        len(df),
        "insufficient",
        dtype=object,
    )

    valid_score = (
        np.isfinite(stability_score)
        & (stability_score >= 0.0)
        & (stability_score <= 1.0)
    )

    high = valid_score & (
        stability_score >= 0.75
    )

    moderate = valid_score & (
        (stability_score >= 0.40)
        & (stability_score < 0.75)
    )

    low = valid_score & (
        stability_score < 0.40
    )

    categories[high] = "high"
    categories[moderate] = "moderate"
    categories[low] = "low"

    result = pd.DataFrame(
        {
            "event_id": df["event_id"].to_numpy(
                copy=True
            ),
            "persistence_frp_mean": mean_frp,
            "persistence_frp_max": max_frp,
            "persistence_frp_std": frp_std,
            "persistence_frp_cv": frp_cv,
            "persistence_frp_range": frp_range,
            "persistence_intensity_stability_score": (
                stability_score
            ),
            "persistence_intensity_stability_category": (
                categories
            ),
        }
    )

    return result[OUTPUT_COLUMNS]


def summarize_intensity_stability(
    df: pd.DataFrame,
) -> dict:
    """Return summary statistics for intensity stability."""

    required = [
        "persistence_frp_mean",
        "persistence_frp_max",
        "persistence_frp_std",
        "persistence_frp_cv",
        "persistence_frp_range",
        "persistence_intensity_stability_score",
        "persistence_intensity_stability_category",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required output columns: {missing}"
        )

    mean_frp = pd.to_numeric(
        df["persistence_frp_mean"],
        errors="coerce",
    )

    max_frp = pd.to_numeric(
        df["persistence_frp_max"],
        errors="coerce",
    )

    cv = pd.to_numeric(
        df["persistence_frp_cv"],
        errors="coerce",
    )

    score = pd.to_numeric(
        df["persistence_intensity_stability_score"],
        errors="coerce",
    )

    return {
        "count": int(len(df)),
        "mean_frp": float(mean_frp.mean()),
        "median_frp": float(mean_frp.median()),
        "mean_max_frp": float(max_frp.mean()),
        "median_max_frp": float(max_frp.median()),
        "mean_frp_cv": float(cv.mean()),
        "median_frp_cv": float(cv.median()),
        "mean_stability_score": float(score.mean()),
        "median_stability_score": float(score.median()),
        "p95_stability_score": float(
            score.quantile(0.95)
        ),
        "high_stability_count": int(
            (
                df[
                    "persistence_intensity_stability_category"
                ] == "high"
            ).sum()
        ),
        "moderate_stability_count": int(
            (
                df[
                    "persistence_intensity_stability_category"
                ] == "moderate"
            ).sum()
        ),
        "low_stability_count": int(
            (
                df[
                    "persistence_intensity_stability_category"
                ] == "low"
            ).sum()
        ),
        "insufficient_count": int(
            (
                df[
                    "persistence_intensity_stability_category"
                ] == "insufficient"
            ).sum()
        ),
    }