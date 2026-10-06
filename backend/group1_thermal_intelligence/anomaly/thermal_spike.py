from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd


REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "event_id",
    "mean_frp",
    "baseline_event_count",
    "baseline_frp_mean",
    "baseline_frp_median",
    "baseline_frp_std",
)

OUTPUT_COLUMNS: Final[tuple[str, ...]] = (
    "event_id",
    "current_frp",
    "baseline_event_count",
    "baseline_frp_mean",
    "baseline_frp_median",
    "baseline_frp_std",
    "thermal_spike_deviation",
    "thermal_spike_z_score",
    "thermal_spike_score",
    "thermal_spike",
    "thermal_spike_category",
)


def validate_thermal_spike_input(
    events: pd.DataFrame,
) -> bool:
    """Validate thermal spike input contract."""

    if not isinstance(events, pd.DataFrame):
        return False

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in events.columns
    ]

    if missing:
        return False

    return True


def build_thermal_spike(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Detect unusually sharp thermal activity relative to
    the historical location baseline.

    Method
    ------
    Central baseline:
        historical median, falling back to historical mean.

    Spike deviation:
        current FRP - central historical FRP.

    Z-score:
        deviation / historical standard deviation.

    When historical standard deviation is zero, the z-score
    is unavailable rather than artificially estimated.

    Score:
        Combines normalized absolute z-score and relative
        increase above the historical baseline.

    Categories:
        insufficient : no historical baseline
        normal       : score < 0.25
        elevated     : 0.25 <= score < 0.50
        high         : 0.50 <= score < 0.75
        extreme      : score >= 0.75
    """

    if not validate_thermal_spike_input(events):
        raise ValueError(
            "Input DataFrame does not satisfy "
            "thermal spike input contract."
        )

    current_frp = pd.to_numeric(
        events["mean_frp"],
        errors="coerce",
    )

    baseline_count = pd.to_numeric(
        events["baseline_event_count"],
        errors="coerce",
    ).fillna(0)

    baseline_mean = pd.to_numeric(
        events["baseline_frp_mean"],
        errors="coerce",
    )

    baseline_median = pd.to_numeric(
        events["baseline_frp_median"],
        errors="coerce",
    )

    baseline_std = pd.to_numeric(
        events["baseline_frp_std"],
        errors="coerce",
    )

    # Median is preferred because it is more robust to
    # historically extreme FRP observations.
    central_baseline = baseline_median.where(
        baseline_median.notna(),
        baseline_mean,
    )

    valid_baseline = (
        (baseline_count > 0)
        & current_frp.notna()
        & central_baseline.notna()
    )

    # Positive values represent an increase above baseline.
    deviation = current_frp - central_baseline

    positive_deviation = deviation.clip(
        lower=0.0
    )

    # Relative increase above baseline.
    relative_increase = pd.Series(
        np.nan,
        index=events.index,
        dtype="float64",
    )

    positive_baseline = central_baseline.abs() > 0

    relative_mask = (
        valid_baseline
        & positive_baseline
    )

    relative_increase.loc[relative_mask] = (
        positive_deviation.loc[relative_mask]
        / central_baseline.loc[relative_mask].abs()
    )

    # Z-score only where historical variation is available.
    z_score = pd.Series(
        np.nan,
        index=events.index,
        dtype="float64",
    )

    z_mask = (
        valid_baseline
        & baseline_std.notna()
        & (baseline_std > 0)
    )

    z_score.loc[z_mask] = (
        deviation.loc[z_mask]
        / baseline_std.loc[z_mask]
    )

    # Normalize the two components to [0, 1].
    z_component = (
        z_score.abs() / 4.0
    ).clip(
        lower=0.0,
        upper=1.0,
    )

    relative_component = (
        relative_increase / 2.0
    ).clip(
        lower=0.0,
        upper=1.0,
    )

    # For a thermal spike, only positive deviations
    # contribute to the score.
    z_positive_component = (
        z_score.clip(lower=0.0) / 4.0
    ).clip(
        lower=0.0,
        upper=1.0,
    )

    # If z-score is unavailable, use relative increase.
    score = pd.Series(
        np.nan,
        index=events.index,
        dtype="float64",
    )

    both_available = (
        valid_baseline
        & z_positive_component.notna()
        & relative_component.notna()
    )

    relative_only = (
        valid_baseline
        & ~both_available
        & relative_component.notna()
    )

    score.loc[both_available] = (
        0.5 * z_positive_component.loc[both_available]
        + 0.5 * relative_component.loc[both_available]
    )

    score.loc[relative_only] = (
        relative_component.loc[relative_only]
    )

    score = score.clip(
        lower=0.0,
        upper=1.0,
    )

    spike = pd.Series(
        False,
        index=events.index,
        dtype=bool,
    )

    spike.loc[
        valid_baseline
        & (deviation > 0)
        & score.notna()
        & (score >= 0.25)
    ] = True

    category = pd.Series(
        "insufficient",
        index=events.index,
        dtype="object",
    )

    normal_mask = (
        valid_baseline
        & score.notna()
        & (score < 0.25)
    )

    elevated_mask = (
        valid_baseline
        & score.notna()
        & (score >= 0.25)
        & (score < 0.50)
    )

    high_mask = (
        valid_baseline
        & score.notna()
        & (score >= 0.50)
        & (score < 0.75)
    )

    extreme_mask = (
        valid_baseline
        & score.notna()
        & (score >= 0.75)
    )

    category.loc[normal_mask] = "normal"
    category.loc[elevated_mask] = "elevated"
    category.loc[high_mask] = "high"
    category.loc[extreme_mask] = "extreme"

    output = pd.DataFrame(
        {
            "event_id": events["event_id"].values,
            "current_frp": current_frp.values,
            "baseline_event_count": baseline_count.astype(
                "int64"
            ).values,
            "baseline_frp_mean": baseline_mean.values,
            "baseline_frp_median": baseline_median.values,
            "baseline_frp_std": baseline_std.values,
            "thermal_spike_deviation": positive_deviation.values,
            "thermal_spike_z_score": z_score.values,
            "thermal_spike_score": score.values,
            "thermal_spike": spike.values,
            "thermal_spike_category": category.values,
        }
    )

    return output.loc[
        :,
        OUTPUT_COLUMNS,
    ].reset_index(drop=True)


def validate_thermal_spike_output(
    output: pd.DataFrame,
) -> bool:
    """Validate thermal spike output contract."""

    if not isinstance(output, pd.DataFrame):
        return False

    if tuple(output.columns) != OUTPUT_COLUMNS:
        return False

    if output.empty:
        return False

    if output["event_id"].isna().any():
        return False

    valid_categories = {
        "insufficient",
        "normal",
        "elevated",
        "high",
        "extreme",
    }

    if not output[
        "thermal_spike_category"
    ].isin(valid_categories).all():
        return False

    valid_scores = output[
        "thermal_spike_score"
    ].dropna()

    if not valid_scores.empty:
        if (
            (valid_scores < 0.0)
            | (valid_scores > 1.0)
        ).any():
            return False

    if output["thermal_spike"].dtype != bool:
        return False

    return True