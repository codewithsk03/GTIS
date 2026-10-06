"""
Overall Persistence Score

Combines validated persistence dimensions into a single
bounded persistence score.

Components:
    - persistence observation count
    - persistence active-day ratio
    - persistence recurrence rate
    - spatial stability
    - intensity stability

The score is an engineered Group 1 feature and is not itself
the industrial-fire classification output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "event_id",
    "persistence_observation_count",
    "persistence_active_day_ratio",
    "persistence_recurrence_rate",
    "persistence_spatial_stability_score",
]


OUTPUT_COLUMNS = [
    "event_id",
    "persistence_observation_count",
    "persistence_active_day_ratio",
    "persistence_recurrence_rate",
    "persistence_spatial_stability_score",
    "persistence_intensity_stability_score",
    "persistence_score",
    "persistence_category",
]


def validate_persistence_score_input(
    df: pd.DataFrame,
) -> None:
    """Validate input required for persistence scoring."""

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


def _normalize_observation_count(
    observation_count: np.ndarray,
) -> np.ndarray:
    """
    Convert observation count into a bounded score.

    Log scaling prevents very large observation counts from
    dominating the overall persistence score.
    """

    score = np.full(
        len(observation_count),
        np.nan,
        dtype=float,
    )

    valid = (
        np.isfinite(observation_count)
        & (observation_count >= 0)
    )

    if valid.any():
        score[valid] = (
            np.log1p(
                observation_count[valid]
            )
            / np.log1p(100.0)
        )

    return np.clip(
        score,
        0.0,
        1.0,
    )


def calculate_persistence_score(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate overall persistence score.

    Weighted components:

        observation score       20%
        active-day ratio        25%
        recurrence rate         20%
        spatial stability       20%
        intensity stability     15%

    All component scores are bounded to [0, 1].

    The final persistence score is also bounded to [0, 1].
    """

    validate_persistence_score_input(df)

    observation_count = pd.to_numeric(
        df["persistence_observation_count"],
        errors="coerce",
    ).to_numpy(dtype=float)

    active_day_ratio = pd.to_numeric(
        df["persistence_active_day_ratio"],
        errors="coerce",
    ).to_numpy(dtype=float)

    recurrence_rate = pd.to_numeric(
        df["persistence_recurrence_rate"],
        errors="coerce",
    ).to_numpy(dtype=float)

    spatial_stability = pd.to_numeric(
        df["persistence_spatial_stability_score"],
        errors="coerce",
    ).to_numpy(dtype=float)

    # The current event-level checkpoint contains mean/max FRP.
    # Use the validated intensity consistency proxy when present.
    if "persistence_intensity_stability_score" in df.columns:
        intensity_stability = pd.to_numeric(
            df["persistence_intensity_stability_score"],
            errors="coerce",
        ).to_numpy(dtype=float)
    else:
        raise ValueError(
            "persistence_intensity_stability_score is required."
        )

    observation_score = _normalize_observation_count(
        observation_count
    )

    active_day_ratio = np.clip(
        active_day_ratio,
        0.0,
        1.0,
    )

    recurrence_rate = np.clip(
        recurrence_rate,
        0.0,
        1.0,
    )

    spatial_stability = np.clip(
        spatial_stability,
        0.0,
        1.0,
    )

    intensity_stability = np.clip(
        intensity_stability,
        0.0,
        1.0,
    )

    components = np.column_stack(
        [
            observation_score,
            active_day_ratio,
            recurrence_rate,
            spatial_stability,
            intensity_stability,
        ]
    )

    valid_components = np.all(
        np.isfinite(components),
        axis=1,
    )

    persistence_score = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    persistence_score[valid_components] = (
        0.20 * observation_score[valid_components]
        + 0.25 * active_day_ratio[valid_components]
        + 0.20 * recurrence_rate[valid_components]
        + 0.20 * spatial_stability[valid_components]
        + 0.15 * intensity_stability[valid_components]
    )

    persistence_score = np.clip(
        persistence_score,
        0.0,
        1.0,
    )

    categories = np.full(
        len(df),
        "insufficient",
        dtype=object,
    )

    valid_score = np.isfinite(
        persistence_score
    )

    very_high = (
        valid_score
        & (persistence_score >= 0.75)
    )

    moderate = (
        valid_score
        & (persistence_score >= 0.40)
        & (persistence_score < 0.75)
    )

    low = (
        valid_score
        & (persistence_score < 0.40)
    )

    categories[very_high] = "high"
    categories[moderate] = "moderate"
    categories[low] = "low"

    result = pd.DataFrame(
        {
            "event_id": df["event_id"].to_numpy(
                copy=True
            ),
            "persistence_observation_count": (
                observation_count
            ),
            "persistence_active_day_ratio": (
                active_day_ratio
            ),
            "persistence_recurrence_rate": (
                recurrence_rate
            ),
            "persistence_spatial_stability_score": (
                spatial_stability
            ),
            "persistence_intensity_stability_score": (
                intensity_stability
            ),
            "persistence_score": persistence_score,
            "persistence_category": categories,
        }
    )

    return result[OUTPUT_COLUMNS]


def summarize_persistence_score(
    df: pd.DataFrame,
) -> dict:
    """Return summary statistics for persistence score."""

    required = [
        "persistence_score",
        "persistence_category",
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

    score = pd.to_numeric(
        df["persistence_score"],
        errors="coerce",
    )

    return {
        "count": int(len(df)),
        "mean_persistence_score": float(
            score.mean()
        ),
        "median_persistence_score": float(
            score.median()
        ),
        "p95_persistence_score": float(
            score.quantile(0.95)
        ),
        "high_count": int(
            (
                df["persistence_category"]
                == "high"
            ).sum()
        ),
        "moderate_count": int(
            (
                df["persistence_category"]
                == "moderate"
            ).sum()
        ),
        "low_count": int(
            (
                df["persistence_category"]
                == "low"
            ).sum()
        ),
        "insufficient_count": int(
            (
                df["persistence_category"]
                == "insufficient"
            ).sum()
        ),
    }