from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_EVENT_COLUMNS = {
    "event_id",
    "mean_frp",
}

BASELINE_COLUMNS = {
    "baseline_event_count",
    "baseline_frp_mean",
    "baseline_frp_median",
    "baseline_frp_std",
    "baseline_frp_min",
    "baseline_frp_max",
    "baseline_frp_p25",
    "baseline_frp_p75",
    "baseline_frp_p90",
    "baseline_frp_p95",
    "baseline_frp_cv",
}

OUTPUT_COLUMNS = [
    "event_id",
    "current_frp",
    "baseline_event_count",
    "baseline_frp_mean",
    "baseline_frp_median",
    "baseline_frp_std",
    "frp_absolute_deviation",
    "frp_relative_deviation",
    "frp_z_score",
    "frp_deviation_score",
    "frp_deviation_category",
]


def validate_frp_deviation_input(events: pd.DataFrame) -> None:
    """Validate FRP deviation input."""

    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame")

    missing = REQUIRED_EVENT_COLUMNS - set(events.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if events["event_id"].isna().any():
        raise ValueError("event_id contains missing values")

    if events["event_id"].duplicated().any():
        raise ValueError("event_id must be unique")

    if not pd.api.types.is_numeric_dtype(events["mean_frp"]):
        raise TypeError("mean_frp must be numeric")


def _safe_numeric(series: pd.Series) -> pd.Series:
    """Convert a Series to numeric safely."""
    return pd.to_numeric(series, errors="coerce")


def _get_column(
    events: pd.DataFrame,
    column: str,
) -> pd.Series:
    """
    Return numeric column if available.

    Missing optional baseline columns are represented by NaN.
    """
    if column in events.columns:
        return _safe_numeric(events[column])

    return pd.Series(
        np.nan,
        index=events.index,
        dtype="float64",
    )


def _calculate_scale(
    baseline_median: pd.Series,
    baseline_mean: pd.Series,
    baseline_std: pd.Series,
) -> pd.Series:
    """
    Calculate a stable deviation scale.

    Primary scale:
        historical standard deviation

    Fallback:
        absolute difference between historical mean and median

    If both are zero/unavailable, z-score is unavailable.

    This is NOT an estimated MAD because the current baseline
    checkpoint does not contain an explicit MAD statistic.
    """

    scale = baseline_std.abs()

    mean_median_difference = (
        baseline_mean - baseline_median
    ).abs()

    scale = scale.where(
        np.isfinite(scale) & (scale > 0),
        mean_median_difference,
    )

    scale = scale.where(
        np.isfinite(scale) & (scale > 0),
        np.nan,
    )

    return scale


def _calculate_score(
    z_score: pd.Series,
    relative_deviation: pd.Series,
) -> pd.Series:
    """
    Combine available deviation signals into [0, 1].

    Z-score contribution:
        |z| = 0  -> 0
        |z| >= 4 -> 1

    Relative deviation contribution:
        0%   -> 0
        200% -> 1
    """

    z_component = pd.Series(
        np.nan,
        index=z_score.index,
        dtype="float64",
    )

    relative_component = pd.Series(
        np.nan,
        index=relative_deviation.index,
        dtype="float64",
    )

    valid_z = np.isfinite(z_score)

    valid_relative = np.isfinite(relative_deviation)

    z_component.loc[valid_z] = (
        np.abs(z_score.loc[valid_z]) / 4.0
    ).clip(0.0, 1.0)

    relative_component.loc[valid_relative] = (
        np.abs(relative_deviation.loc[valid_relative]) / 2.0
    ).clip(0.0, 1.0)

    score = pd.concat(
        [
            z_component,
            relative_component,
        ],
        axis=1,
    ).mean(
        axis=1,
        skipna=True,
    )

    no_signal = (
        ~valid_z
        & ~valid_relative
    )

    score.loc[no_signal] = np.nan

    return score.clip(0.0, 1.0)


def _categorize_score(
    score: pd.Series,
) -> pd.Series:
    """
    Categorize FRP deviation.

    insufficient : no usable historical baseline
    normal       : score < 0.25
    elevated     : 0.25 - < 0.50
    high         : 0.50 - < 0.75
    extreme      : >= 0.75
    """

    category = pd.Series(
        "insufficient",
        index=score.index,
        dtype="object",
    )

    valid = np.isfinite(score)

    category.loc[
        valid & (score < 0.25)
    ] = "normal"

    category.loc[
        valid
        & (score >= 0.25)
        & (score < 0.50)
    ] = "elevated"

    category.loc[
        valid
        & (score >= 0.50)
        & (score < 0.75)
    ] = "high"

    category.loc[
        valid & (score >= 0.75)
    ] = "extreme"

    return category


def build_frp_deviation(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build historical-baseline FRP deviation features.

    Required input columns:
        event_id
        mean_frp

    Baseline columns:
        baseline_event_count
        baseline_frp_mean
        baseline_frp_median
        baseline_frp_std
        baseline_frp_min
        baseline_frp_max
        baseline_frp_p25
        baseline_frp_p75
        baseline_frp_p90
        baseline_frp_p95
        baseline_frp_cv

    The baseline represents historical information available before
    the current event. No future observations are introduced here.
    """

    validate_frp_deviation_input(events)

    df = events.copy()

    # ---------------------------------------------------------
    # Current FRP
    # ---------------------------------------------------------

    current_frp = _safe_numeric(
        df["mean_frp"]
    )

    # ---------------------------------------------------------
    # Historical baseline
    # ---------------------------------------------------------

    baseline_event_count = _get_column(
        df,
        "baseline_event_count",
    )

    baseline_mean = _get_column(
        df,
        "baseline_frp_mean",
    )

    baseline_median = _get_column(
        df,
        "baseline_frp_median",
    )

    baseline_std = _get_column(
        df,
        "baseline_frp_std",
    )

    # ---------------------------------------------------------
    # Central baseline
    # ---------------------------------------------------------

    central_baseline = baseline_median.where(
        np.isfinite(baseline_median),
        baseline_mean,
    )

    # ---------------------------------------------------------
    # Absolute deviation
    # ---------------------------------------------------------

    absolute_deviation = (
        current_frp - central_baseline
    ).abs()

    # ---------------------------------------------------------
    # Relative deviation
    # ---------------------------------------------------------

    relative_deviation = pd.Series(
        np.nan,
        index=df.index,
        dtype="float64",
    )

    denominator = central_baseline.abs()

    valid_relative = (
        np.isfinite(current_frp)
        & np.isfinite(central_baseline)
        & (denominator > 0)
    )

    relative_deviation.loc[valid_relative] = (
        (
            current_frp.loc[valid_relative]
            - central_baseline.loc[valid_relative]
        ).abs()
        / denominator.loc[valid_relative]
    )

    # ---------------------------------------------------------
    # Z-score
    # ---------------------------------------------------------

    scale = _calculate_scale(
        baseline_median=baseline_median,
        baseline_mean=baseline_mean,
        baseline_std=baseline_std,
    )

    z_score = pd.Series(
        np.nan,
        index=df.index,
        dtype="float64",
    )

    valid_z = (
        np.isfinite(current_frp)
        & np.isfinite(central_baseline)
        & np.isfinite(scale)
        & (scale > 0)
    )

    z_score.loc[valid_z] = (
        (
            current_frp.loc[valid_z]
            - central_baseline.loc[valid_z]
        )
        / scale.loc[valid_z]
    )

    # ---------------------------------------------------------
    # Final anomaly score
    # ---------------------------------------------------------

    deviation_score = _calculate_score(
        z_score=z_score,
        relative_deviation=relative_deviation,
    )

    # ---------------------------------------------------------
    # Category
    # ---------------------------------------------------------

    deviation_category = _categorize_score(
        deviation_score
    )

    # ---------------------------------------------------------
    # Output
    # ---------------------------------------------------------

    output = pd.DataFrame(
        {
            "event_id": df["event_id"].values,

            "current_frp":
                current_frp.values,

            "baseline_event_count":
                baseline_event_count.values,

            "baseline_frp_mean":
                baseline_mean.values,

            "baseline_frp_median":
                baseline_median.values,

            "baseline_frp_std":
                baseline_std.values,

            "frp_absolute_deviation":
                absolute_deviation.values,

            "frp_relative_deviation":
                relative_deviation.values,

            "frp_z_score":
                z_score.values,

            "frp_deviation_score":
                deviation_score.values,

            "frp_deviation_category":
                deviation_category.values,
        }
    )

    return output[OUTPUT_COLUMNS]


def validate_frp_deviation_output(
    output: pd.DataFrame,
) -> bool:
    """Validate FRP deviation output."""

    if not isinstance(output, pd.DataFrame):
        return False

    if list(output.columns) != OUTPUT_COLUMNS:
        return False

    if output["event_id"].isna().any():
        return False

    if output["event_id"].duplicated().any():
        return False

    numeric_columns = [
        "current_frp",
        "baseline_event_count",
        "baseline_frp_mean",
        "baseline_frp_median",
        "baseline_frp_std",
        "frp_absolute_deviation",
        "frp_relative_deviation",
        "frp_z_score",
        "frp_deviation_score",
    ]

    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(
            output[column]
        ):
            return False

    scores = output[
        "frp_deviation_score"
    ].dropna()

    if len(scores) > 0:

        if not np.isfinite(scores).all():
            return False

        if (scores < 0).any():
            return False

        if (scores > 1).any():
            return False

    valid_categories = {
        "insufficient",
        "normal",
        "elevated",
        "high",
        "extreme",
    }

    categories = set(
        output[
            "frp_deviation_category"
        ].dropna().unique()
    )

    if not categories.issubset(
        valid_categories
    ):
        return False

    if len(output) == 0:
        return False

    return True


__all__ = [
    "OUTPUT_COLUMNS",
    "build_frp_deviation",
    "validate_frp_deviation_input",
    "validate_frp_deviation_output",
]