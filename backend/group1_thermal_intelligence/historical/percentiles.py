"""
Historical FRP percentile features for THERMO-GUARD.

This module standardizes percentile information already calculated
by the FRP distribution stage.

It intentionally does not recompute historical distributions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "event_id",
    "historical_frp_count",
    "historical_frp_p25",
    "historical_frp_p50",
    "historical_frp_p75",
    "historical_frp_p90",
    "historical_frp_p95",
    "historical_frp_p99",
    "current_frp_percentile",
    "frp_distribution_category",
}


OUTPUT_COLUMNS = [
    "event_id",
    "historical_frp_count",
    "historical_frp_p25",
    "historical_frp_p50",
    "historical_frp_p75",
    "historical_frp_p90",
    "historical_frp_p95",
    "historical_frp_p99",
    "current_frp_percentile",
    "percentile_band",
    "percentile_deviation_from_p50",
    "percentile_deviation_from_p95",
    "percentile_available",
]


def validate_percentile_input(
    frp_distribution: pd.DataFrame,
) -> None:
    """
    Validate FRP distribution input.
    """

    if not isinstance(
        frp_distribution,
        pd.DataFrame,
    ):
        raise TypeError(
            "frp_distribution must be a pandas DataFrame."
        )

    missing = (
        REQUIRED_COLUMNS
        - set(frp_distribution.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if frp_distribution.empty:
        raise ValueError(
            "FRP distribution dataframe is empty."
        )

    if frp_distribution["event_id"].isna().any():
        raise ValueError(
            "event_id contains missing values."
        )


def _numeric(
    series: pd.Series,
) -> pd.Series:
    """
    Convert a series to numeric and replace infinities.
    """

    return pd.to_numeric(
        series,
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )


def classify_percentile_band(
    percentile: pd.Series,
) -> pd.Series:
    """
    Classify current FRP percentile.

    Bands:
        <=25   low
        <=50   normal
        <=75   elevated
        <=95   high
        >95    extreme
    """

    values = _numeric(
        percentile
    )

    result = pd.Series(
        "insufficient",
        index=values.index,
        dtype="object",
    )

    result.loc[
        values.notna() & (values <= 25)
    ] = "low"

    result.loc[
        values.notna()
        & (values > 25)
        & (values <= 50)
    ] = "normal"

    result.loc[
        values.notna()
        & (values > 50)
        & (values <= 75)
    ] = "elevated"

    result.loc[
        values.notna()
        & (values > 75)
        & (values <= 95)
    ] = "high"

    result.loc[
        values.notna()
        & (values > 95)
    ] = "extreme"

    return result


def build_percentiles(
    frp_distribution: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build standardized historical FRP percentile features.

    The calculation reuses the already validated FRP distribution
    checkpoint rather than recomputing historical distributions.
    """

    validate_percentile_input(
        frp_distribution
    )

    output = frp_distribution[
        [
            "event_id",
            "historical_frp_count",
            "historical_frp_p25",
            "historical_frp_p50",
            "historical_frp_p75",
            "historical_frp_p90",
            "historical_frp_p95",
            "historical_frp_p99",
            "current_frp_percentile",
        ]
    ].copy()

    p50 = _numeric(
        output["historical_frp_p50"]
    )

    p95 = _numeric(
        output["historical_frp_p95"]
    )

    current = _numeric(
        output["current_frp_percentile"]
    )

    output["percentile_band"] = (
        classify_percentile_band(
            current
        )
    )

    # Difference of the current percentile from
    # the median and high-threshold percentile.
    output[
        "percentile_deviation_from_p50"
    ] = current - 50.0

    output[
        "percentile_deviation_from_p95"
    ] = current - 95.0

    # A percentile is considered available only when
    # historical observations exist and current percentile
    # is finite.
    historical_count = _numeric(
        output["historical_frp_count"]
    )

    output["percentile_available"] = (
        historical_count.gt(0)
        & current.notna()
    )

    return output[
        OUTPUT_COLUMNS
    ].reset_index(
        drop=True
    )


def validate_percentile_output(
    output: pd.DataFrame,
) -> None:
    """
    Validate standardized percentile output.
    """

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

    if output.empty:
        raise ValueError(
            "Percentile output is empty."
        )

    if output["event_id"].isna().any():
        raise ValueError(
            "event_id contains missing values."
        )

    percentile = _numeric(
        output["current_frp_percentile"]
    )

    valid_percentile = percentile.dropna()

    if (
        (valid_percentile < 0)
        | (valid_percentile > 100)
    ).any():
        raise ValueError(
            "current_frp_percentile must be "
            "between 0 and 100."
        )

    for column in [
        "historical_frp_p25",
        "historical_frp_p50",
        "historical_frp_p75",
        "historical_frp_p90",
        "historical_frp_p95",
        "historical_frp_p99",
    ]:
        values = _numeric(
            output[column]
        )

        if np.isinf(values).any():
            raise ValueError(
                f"{column} contains infinite values."
            )

    valid_bands = {
        "low",
        "normal",
        "elevated",
        "high",
        "extreme",
        "insufficient",
    }

    bands = set(
        output["percentile_band"]
        .dropna()
        .unique()
    )

    invalid_bands = (
        bands - valid_bands
    )

    if invalid_bands:
        raise ValueError(
            f"Invalid percentile bands: "
            f"{invalid_bands}"
        )

    if output["percentile_available"].isna().any():
        raise ValueError(
            "percentile_available contains missing values."
        )

    print(
        "Percentile validation: PASS"
    )