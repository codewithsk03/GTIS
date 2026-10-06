"""
Satellite evidence integration for THERMO-GUARD.

Combines:
- temporal scene coverage
- cloud quality
- spectral features
- temporal spectral change

This module produces contextual satellite evidence.
It does NOT claim that satellite imagery alone proves a fire.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


REQUIRED_TEMPORAL_COLUMNS = {
    "scene_id",
    "source_id",
    "acquisition_time",
    "temporal_phase",
    "cloud_cover",
}

SPECTRAL_FEATURES = [
    "ndvi",
    "ndmi",
    "ndbi",
    "nbr",
    "ndsi",
]

OUTPUT_COLUMNS = [
    "event_id",
    "scene_count",
    "source_count",
    "before_scene_count",
    "event_scene_count",
    "after_scene_count",
    "clear_scene_count",
    "usable_scene_count",
    "mean_cloud_cover",
    "best_cloud_cover",
    "has_before_reference",
    "has_event_reference",
    "has_after_reference",
    "ndvi_change",
    "ndmi_change",
    "ndbi_change",
    "nbr_change",
    "ndsi_change",
    "spectral_change_available",
    "satellite_evidence_score",
    "satellite_evidence_category",
]


def validate_temporal_results(
    temporal_results: pd.DataFrame,
) -> None:
    """Validate temporal comparison records."""

    if not isinstance(
        temporal_results,
        pd.DataFrame,
    ):
        raise TypeError(
            "temporal_results must be a pandas DataFrame."
        )

    missing = (
        REQUIRED_TEMPORAL_COLUMNS
        - set(temporal_results.columns)
    )

    if missing:
        raise ValueError(
            f"Missing temporal columns: {sorted(missing)}"
        )

    if temporal_results.empty:
        raise ValueError(
            "temporal_results is empty."
        )

    valid_phases = {
        "before",
        "event",
        "after",
    }

    phases = set(
        temporal_results["temporal_phase"]
        .dropna()
        .unique()
    )

    invalid = phases - valid_phases

    if invalid:
        raise ValueError(
            f"Invalid temporal phases: {invalid}"
        )


def validate_spectral_change(
    spectral_change: Optional[pd.DataFrame],
) -> None:
    """Validate optional temporal spectral-change records."""

    if spectral_change is None:
        return

    if not isinstance(
        spectral_change,
        pd.DataFrame,
    ):
        raise TypeError(
            "spectral_change must be a pandas DataFrame or None."
        )

    if spectral_change.empty:
        return

    for feature in SPECTRAL_FEATURES:
        column = f"{feature}_change"

        if column in spectral_change.columns:
            values = pd.to_numeric(
                spectral_change[column],
                errors="coerce",
            )

            if values.isna().any():
                raise ValueError(
                    f"{column} contains invalid values."
                )

            if np.isinf(values).any():
                raise ValueError(
                    f"{column} contains infinite values."
                )


def _mean_or_nan(
    values: pd.Series,
) -> float:
    """Return finite mean or NaN."""

    numeric = pd.to_numeric(
        values,
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    if numeric.empty:
        return np.nan

    return float(numeric.mean())


def _calculate_change_magnitude(
    spectral_change: Optional[pd.DataFrame],
) -> float:
    """
    Calculate normalized aggregate spectral-change magnitude.

    The value is clipped to [0, 1].
    """

    if spectral_change is None:
        return 0.0

    available = []

    for feature in SPECTRAL_FEATURES:
        column = f"{feature}_change"

        if column not in spectral_change.columns:
            continue

        values = pd.to_numeric(
            spectral_change[column],
            errors="coerce",
        ).dropna()

        if values.empty:
            continue

        available.append(
            float(values.abs().mean())
        )

    if not available:
        return 0.0

    magnitude = float(
        np.mean(available)
    )

    # Normalized difference indices have a natural
    # practical range of [-1, 1].
    return float(
        np.clip(magnitude, 0.0, 1.0)
    )


def _calculate_evidence_score(
    *,
    has_before_reference: bool,
    has_event_reference: bool,
    has_after_reference: bool,
    usable_scene_count: int,
    source_count: int,
    spectral_change_available: bool,
    spectral_change_magnitude: float,
    best_cloud_cover: float,
) -> float:
    """
    Calculate a contextual satellite-evidence score.

    This is an evidence quality/support score, not a fire probability.
    """

    score = 0.0

    # Temporal reference coverage: 40%
    temporal_score = (
        0.15 * float(has_before_reference)
        + 0.10 * float(has_event_reference)
        + 0.15 * float(has_after_reference)
    )

    score += temporal_score

    # Scene usability: 20%
    if usable_scene_count > 0:
        score += 0.20

    # Multi-source confirmation: 15%
    if source_count >= 2:
        score += 0.15
    elif source_count == 1:
        score += 0.08

    # Spectral change availability: 15%
    if spectral_change_available:
        score += (
            0.15
            * min(
                spectral_change_magnitude / 0.25,
                1.0,
            )
        )

    # Best-scene quality: 10%
    if np.isfinite(best_cloud_cover):
        cloud_quality = (
            1.0
            - best_cloud_cover / 100.0
        )

        score += (
            0.10
            * np.clip(
                cloud_quality,
                0.0,
                1.0,
            )
        )

    return float(
        np.clip(score, 0.0, 1.0)
    )


def _categorize_evidence(
    score: float,
) -> str:
    """
    Convert evidence score to a qualitative category.
    """

    if not np.isfinite(score):
        return "insufficient"

    if score >= 0.75:
        return "strong"

    if score >= 0.50:
        return "moderate"

    if score >= 0.25:
        return "weak"

    return "insufficient"


def build_satellite_evidence(
    temporal_results: pd.DataFrame,
    *,
    spectral_change: Optional[pd.DataFrame] = None,
    event_id: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build one satellite-evidence summary record per thermal event.

    Parameters
    ----------
    temporal_results:
        Output from temporal_comparison.py.

    spectral_change:
        Optional output from calculate_spectral_change().

    event_id:
        Optional event identifier. If omitted, it is taken from
        temporal_results when available.

    Returns
    -------
    pandas.DataFrame
        One-row satellite evidence summary.
    """

    validate_temporal_results(
        temporal_results
    )

    validate_spectral_change(
        spectral_change
    )

    results = temporal_results.copy()

    if event_id is None:
        if "event_id" not in results.columns:
            raise ValueError(
                "event_id must be supplied when "
                "temporal_results has no event_id."
            )

        unique_events = (
            results["event_id"]
            .dropna()
            .unique()
        )

        if len(unique_events) != 1:
            raise ValueError(
                "temporal_results must contain "
                "exactly one event."
            )

        event_id = str(
            unique_events[0]
        )

    phases = results[
        "temporal_phase"
    ]

    usable = results[
        results["cloud_cover"] <= 60.0
    ].copy()

    clear = results[
        results["cloud_cover"] < 20.0
    ].copy()

    before_count = int(
        (phases == "before").sum()
    )

    event_count = int(
        (phases == "event").sum()
    )

    after_count = int(
        (phases == "after").sum()
    )

    source_count = int(
        results["source_id"]
        .nunique()
    )

    scene_count = int(
        len(results)
    )

    usable_scene_count = int(
        len(usable)
    )

    clear_scene_count = int(
        len(clear)
    )

    mean_cloud = _mean_or_nan(
        results["cloud_cover"]
    )

    best_cloud = _mean_or_nan(
        results["cloud_cover"]
        .nsmallest(1)
    )

    has_before = (
        before_count > 0
    )

    has_event = (
        event_count > 0
    )

    has_after = (
        after_count > 0
    )

    spectral_available = (
        spectral_change is not None
        and not spectral_change.empty
    )

    spectral_magnitude = (
        _calculate_change_magnitude(
            spectral_change
        )
    )

    spectral_values = {}

    for feature in SPECTRAL_FEATURES:
        column = f"{feature}_change"

        if (
            spectral_change is not None
            and column in spectral_change.columns
        ):
            spectral_values[
                f"{feature}_change"
            ] = _mean_or_nan(
                spectral_change[column]
            )
        else:
            spectral_values[
                f"{feature}_change"
            ] = np.nan

    evidence_score = (
        _calculate_evidence_score(
            has_before_reference=has_before,
            has_event_reference=has_event,
            has_after_reference=has_after,
            usable_scene_count=usable_scene_count,
            source_count=source_count,
            spectral_change_available=spectral_available,
            spectral_change_magnitude=spectral_magnitude,
            best_cloud_cover=best_cloud,
        )
    )

    record = {
        "event_id": event_id,
        "scene_count": scene_count,
        "source_count": source_count,
        "before_scene_count": before_count,
        "event_scene_count": event_count,
        "after_scene_count": after_count,
        "clear_scene_count": clear_scene_count,
        "usable_scene_count": usable_scene_count,
        "mean_cloud_cover": mean_cloud,
        "best_cloud_cover": best_cloud,
        "has_before_reference": has_before,
        "has_event_reference": has_event,
        "has_after_reference": has_after,
        **spectral_values,
        "spectral_change_available": spectral_available,
        "satellite_evidence_score": evidence_score,
        "satellite_evidence_category": (
            _categorize_evidence(
                evidence_score
            )
        ),
    }

    return pd.DataFrame(
        [record],
        columns=OUTPUT_COLUMNS,
    )


def validate_satellite_evidence_output(
    output: pd.DataFrame,
) -> None:
    """Validate standardized satellite evidence output."""

    if not isinstance(
        output,
        pd.DataFrame,
    ):
        raise TypeError(
            "output must be a pandas DataFrame."
        )

    missing = (
        set(OUTPUT_COLUMNS)
        - set(output.columns)
    )

    if missing:
        raise ValueError(
            f"Missing output columns: {sorted(missing)}"
        )

    if len(output) != 1:
        raise ValueError(
            "Satellite evidence output must "
            "contain exactly one row per event."
        )

    score = pd.to_numeric(
        output["satellite_evidence_score"],
        errors="coerce",
    )

    if score.isna().any():
        raise ValueError(
            "satellite_evidence_score contains invalid values."
        )

    if ((score < 0) | (score > 1)).any():
        raise ValueError(
            "satellite_evidence_score must be "
            "between 0 and 1."
        )

    valid_categories = {
        "strong",
        "moderate",
        "weak",
        "insufficient",
    }

    categories = set(
        output[
            "satellite_evidence_category"
        ]
        .dropna()
        .unique()
    )

    invalid = (
        categories - valid_categories
    )

    if invalid:
        raise ValueError(
            f"Invalid evidence categories: {invalid}"
        )

    print(
        "Satellite evidence validation: PASS"
    )