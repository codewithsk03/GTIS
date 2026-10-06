"""
Temporal satellite imagery comparison utilities for THERMO-GUARD.

This module compares satellite observations before, during, and after
a thermal event.

The output represents contextual change evidence.
It does NOT prove that an event is a fire.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "scene_id",
    "source_id",
    "acquisition_time",
    "cloud_cover",
}


OUTPUT_COLUMNS = [
    "event_id",
    "scene_id",
    "source_id",
    "acquisition_time",
    "temporal_phase",
    "days_from_event",
    "cloud_cover",
    "change_reference_available",
]


def validate_temporal_input(
    scenes: pd.DataFrame,
) -> None:
    """
    Validate satellite scene metadata used for temporal comparison.
    """

    if not isinstance(scenes, pd.DataFrame):
        raise TypeError(
            "scenes must be a pandas DataFrame."
        )

    missing = REQUIRED_COLUMNS - set(scenes.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if scenes.empty:
        raise ValueError(
            "Scene dataframe is empty."
        )

    if scenes["scene_id"].isna().any():
        raise ValueError(
            "scene_id contains missing values."
        )

    if scenes["source_id"].isna().any():
        raise ValueError(
            "source_id contains missing values."
        )

    parsed_time = pd.to_datetime(
        scenes["acquisition_time"],
        errors="coerce",
    )

    if parsed_time.isna().any():
        raise ValueError(
            "acquisition_time contains invalid timestamps."
        )

    cloud = pd.to_numeric(
        scenes["cloud_cover"],
        errors="coerce",
    )

    if cloud.isna().any():
        raise ValueError(
            "cloud_cover contains invalid values."
        )

    if ((cloud < 0) | (cloud > 100)).any():
        raise ValueError(
            "cloud_cover must be between 0 and 100."
        )


def assign_temporal_phase(
    days_from_event: pd.Series,
    *,
    before_days: int = 30,
    after_days: int = 30,
) -> pd.Series:
    """
    Assign each satellite observation to a temporal phase.

    Definitions
    -----------
    before:
        Observation occurred before the thermal event.

    event:
        Observation occurred on the same calendar date as the event.

    after:
        Observation occurred after the thermal event.

    outside:
        Observation lies outside the configured temporal window.
    """

    if before_days < 0:
        raise ValueError(
            "before_days must be >= 0."
        )

    if after_days < 0:
        raise ValueError(
            "after_days must be >= 0."
        )

    values = pd.to_numeric(
        days_from_event,
        errors="coerce",
    )

    result = pd.Series(
        "outside",
        index=values.index,
        dtype="object",
    )

    result.loc[
        (values < 0)
        & (values >= -before_days)
    ] = "before"

    result.loc[
        values == 0
    ] = "event"

    result.loc[
        (values > 0)
        & (values <= after_days)
    ] = "after"

    return result


def build_temporal_comparison(
    scenes: pd.DataFrame,
    event_id: str,
    event_time: str | pd.Timestamp,
    *,
    before_days: int = 30,
    after_days: int = 30,
    source_ids: Optional[Iterable[str]] = None,
    max_cloud_cover: float = 80.0,
) -> pd.DataFrame:
    """
    Build before/event/after satellite observation groups.

    Parameters
    ----------
    scenes:
        Satellite scene metadata.

    event_id:
        Thermal event identifier.

    event_time:
        Thermal event timestamp.

    before_days:
        Historical comparison window.

    after_days:
        Post-event comparison window.

    source_ids:
        Optional satellite source filter.

    max_cloud_cover:
        Maximum accepted cloud-cover percentage.

    Returns
    -------
    pd.DataFrame
        Standardized temporal comparison records.
    """

    validate_temporal_input(scenes)

    if not event_id:
        raise ValueError(
            "event_id must be a non-empty string."
        )

    event_time = pd.Timestamp(event_time)

    if not 0 <= max_cloud_cover <= 100:
        raise ValueError(
            "max_cloud_cover must be between 0 and 100."
        )

    output = scenes.copy()

    output["acquisition_time"] = pd.to_datetime(
        output["acquisition_time"],
        errors="coerce",
    )

    output["cloud_cover"] = pd.to_numeric(
        output["cloud_cover"],
        errors="coerce",
    )

    if source_ids is not None:
        source_ids = set(source_ids)

        output = output[
            output["source_id"].isin(source_ids)
        ].copy()

    output = output[
        output["cloud_cover"] <= max_cloud_cover
    ].copy()

    output["days_from_event"] = (
        (
            output["acquisition_time"]
            - event_time
        )
        .dt.total_seconds()
        / 86400.0
    )

    output["temporal_phase"] = assign_temporal_phase(
        output["days_from_event"],
        before_days=before_days,
        after_days=after_days,
    )

    output = output[
        output["temporal_phase"] != "outside"
    ].copy()

    output["event_id"] = event_id

    output["change_reference_available"] = (
        output["temporal_phase"]
        .isin(["before", "after"])
    )

    output = output[
        OUTPUT_COLUMNS
    ].sort_values(
        ["days_from_event", "cloud_cover"],
        kind="mergesort",
    ).reset_index(drop=True)

    return output


def calculate_temporal_coverage(
    temporal_results: pd.DataFrame,
) -> dict:
    """
    Calculate basic temporal coverage statistics.
    """

    if temporal_results.empty:
        return {
            "before_count": 0,
            "event_count": 0,
            "after_count": 0,
            "has_before_reference": False,
            "has_after_reference": False,
        }

    counts = (
        temporal_results["temporal_phase"]
        .value_counts()
    )

    before_count = int(
        counts.get("before", 0)
    )

    event_count = int(
        counts.get("event", 0)
    )

    after_count = int(
        counts.get("after", 0)
    )

    return {
        "before_count": before_count,
        "event_count": event_count,
        "after_count": after_count,
        "has_before_reference": before_count > 0,
        "has_after_reference": after_count > 0,
    }


def validate_temporal_output(
    output: pd.DataFrame,
) -> None:
    """
    Validate temporal comparison output.
    """

    if not isinstance(output, pd.DataFrame):
        raise TypeError(
            "output must be a pandas DataFrame."
        )

    missing = set(OUTPUT_COLUMNS) - set(
        output.columns
    )

    if missing:
        raise ValueError(
            f"Missing output columns: {sorted(missing)}"
        )

    if output.empty:
        print(
            "Temporal comparison validation: "
            "PASS (no temporal matches)"
        )
        return

    valid_phases = {
        "before",
        "event",
        "after",
    }

    invalid_phases = set(
        output["temporal_phase"].dropna().unique()
    ) - valid_phases

    if invalid_phases:
        raise ValueError(
            f"Invalid temporal phases: {invalid_phases}"
        )

    if output["event_id"].isna().any():
        raise ValueError(
            "event_id contains missing values."
        )

    if output["scene_id"].isna().any():
        raise ValueError(
            "scene_id contains missing values."
        )

    if output["days_from_event"].isna().any():
        raise ValueError(
            "days_from_event contains missing values."
        )

    if (output["cloud_cover"] < 0).any() or (
        output["cloud_cover"] > 100
    ).any():
        raise ValueError(
            "Invalid cloud-cover values."
        )

    print(
        "Temporal comparison validation: PASS"
    )