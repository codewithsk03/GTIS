from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "event_id",
    "persistence_score",
    "persistence_frequency_category",
    "persistence_spatial_stability_category",
    "persistence_intensity_stability_category",
    "flare_match_found",
    "flare_match_strength",
]


def validate_routine_vs_abnormal_input(
    df: pd.DataFrame,
) -> None:
    """Validate inputs required for routine-vs-abnormal analysis."""

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id found")

    numeric_columns = [
        "persistence_score",
    ]

    for col in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{col} must be numeric")

        if df[col].isna().any():
            raise ValueError(f"NaN values found in {col}")

    if (
        (df["persistence_score"] < 0)
        | (df["persistence_score"] > 1)
    ).any():
        raise ValueError(
            "persistence_score must be within [0, 1]"
        )


def build_routine_vs_abnormal(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a rule-based routine-vs-abnormal behavior signal.

    This module describes historical behavior patterns.
    It does not establish that an event is a fire.

    Higher abnormality score means the event behavior is
    less consistent with a routine persistent source.
    """

    validate_routine_vs_abnormal_input(df)

    out = df[
        [
            "event_id",
            "persistence_score",
            "persistence_frequency_category",
            "persistence_spatial_stability_category",
            "persistence_intensity_stability_category",
            "flare_match_found",
            "flare_match_strength",
        ]
    ].copy()

    # --------------------------------------------------------
    # Routine behavior components
    # --------------------------------------------------------

    frequency_routine = np.select(
        [
            out["persistence_frequency_category"]
            .eq("high"),
            out["persistence_frequency_category"]
            .eq("moderate"),
            out["persistence_frequency_category"]
            .eq("low"),
        ],
        [
            1.0,
            0.65,
            0.25,
        ],
        default=0.0,
    )

    spatial_routine = np.select(
        [
            out["persistence_spatial_stability_category"]
            .eq("high"),
            out["persistence_spatial_stability_category"]
            .eq("moderate"),
            out["persistence_spatial_stability_category"]
            .eq("low"),
        ],
        [
            1.0,
            0.65,
            0.25,
        ],
        default=0.0,
    )

    intensity_routine = np.select(
        [
            out["persistence_intensity_stability_category"]
            .eq("high"),
            out["persistence_intensity_stability_category"]
            .eq("moderate"),
            out["persistence_intensity_stability_category"]
            .eq("low"),
        ],
        [
            1.0,
            0.65,
            0.25,
        ],
        default=0.0,
    )

    # --------------------------------------------------------
    # Flare evidence
    # --------------------------------------------------------

    flare_routine = np.select(
        [
            (
                out["flare_match_found"]
                & out["flare_match_strength"]
                .eq("strong")
            ),
            (
                out["flare_match_found"]
                & out["flare_match_strength"]
                .eq("moderate")
            ),
            (
                out["flare_match_found"]
                & out["flare_match_strength"]
                .eq("weak")
            ),
        ],
        [
            1.0,
            0.85,
            0.70,
        ],
        default=0.0,
    )

    # --------------------------------------------------------
    # Composite routine score
    # --------------------------------------------------------

    routine_score = (
        0.30 * out["persistence_score"].to_numpy()
        + 0.25 * frequency_routine
        + 0.20 * spatial_routine
        + 0.15 * intensity_routine
        + 0.10 * flare_routine
    )

    routine_score = np.clip(
        routine_score,
        0.0,
        1.0,
    )

    # --------------------------------------------------------
    # Abnormality score
    # --------------------------------------------------------

    abnormality_score = 1.0 - routine_score

    # --------------------------------------------------------
    # Behavior classification
    # --------------------------------------------------------

    behavior_category = np.select(
        [
            abnormality_score >= 0.70,
            abnormality_score >= 0.40,
        ],
        [
            "abnormal",
            "transitional",
        ],
        default="routine",
    )

    out["routine_score"] = routine_score
    out["abnormality_score"] = abnormality_score
    out["behavior_category"] = behavior_category

    return out


def validate_routine_vs_abnormal_output(
    df: pd.DataFrame,
    expected_rows: Optional[int] = None,
) -> None:
    """Validate routine-vs-abnormal output."""

    required_columns = [
        "event_id",
        "persistence_score",
        "persistence_frequency_category",
        "persistence_spatial_stability_category",
        "persistence_intensity_stability_category",
        "flare_match_found",
        "flare_match_strength",
        "routine_score",
        "abnormality_score",
        "behavior_category",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if expected_rows is not None:
        if len(df) != expected_rows:
            raise ValueError(
                f"Row count mismatch: expected "
                f"{expected_rows}, got {len(df)}"
            )

    if df["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id found")

    for col in [
        "routine_score",
        "abnormality_score",
    ]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{col} must be numeric")

        if df[col].isna().any():
            raise ValueError(f"NaN values found in {col}")

        if (
            (df[col] < -1e-12)
            | (df[col] > 1 + 1e-12)
        ).any():
            raise ValueError(
                f"{col} contains values outside [0, 1]"
            )

    valid_categories = {
        "routine",
        "transitional",
        "abnormal",
    }

    if not set(
        df["behavior_category"].unique()
    ).issubset(valid_categories):
        raise ValueError(
            "Unexpected behavior_category found"
        )

    # Routine + abnormality should sum to approximately 1.
    score_sum = (
        df["routine_score"]
        + df["abnormality_score"]
    )

    if not np.allclose(
        score_sum.to_numpy(),
        1.0,
        atol=1e-10,
    ):
        raise ValueError(
            "routine_score + abnormality_score "
            "must equal 1"
        )

    print(
        "Routine-vs-abnormal output validation: PASS"
    )