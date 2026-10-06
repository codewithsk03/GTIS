from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_EVENT_COLUMNS = [
    "event_id",
    "start_time",
]

OUTPUT_COLUMNS = [
    "event_id",
    "event_timestamp",
    "event_month",
    "event_quarter",
    "event_day_of_year",
    "season",
    "seasonal_period",
    "seasonal_activity_count",
    "seasonal_activity_ratio",
    "seasonal_recurrence_count",
    "seasonal_recurrence_ratio",
    "month_historical_count",
    "month_expected_count",
    "month_activity_ratio",
    "seasonal_activity_category",
]


def validate_seasonality_input(events: pd.DataFrame) -> None:

    if not isinstance(events, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = [
        c for c in REQUIRED_EVENT_COLUMNS
        if c not in events.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if events.empty:
        raise ValueError("Input DataFrame is empty.")

    if events["event_id"].isna().any():
        raise ValueError("event_id contains missing values.")

    if events["event_id"].duplicated().any():
        raise ValueError("event_id must be unique.")

    timestamps = pd.to_datetime(
        events["start_time"],
        errors="coerce",
    )

    if timestamps.isna().all():
        raise ValueError(
            "start_time does not contain valid timestamps."
        )


def _assign_season(month: pd.Series) -> pd.Series:

    conditions = [
        month.isin([12, 1, 2]),
        month.isin([3, 4, 5]),
        month.isin([6, 7, 8, 9]),
        month.isin([10, 11]),
    ]

    choices = [
        "winter",
        "pre_monsoon",
        "monsoon",
        "post_monsoon",
    ]

    return pd.Series(
        np.select(
            conditions,
            choices,
            default="unknown",
        ),
        index=month.index,
        dtype="object",
    )


def _assign_seasonal_period(month: pd.Series) -> pd.Series:

    conditions = [
        month.isin([12, 1, 2]),
        month.isin([3, 4, 5]),
        month.isin([6, 7, 8, 9]),
        month.isin([10, 11]),
    ]

    choices = [
        "DJF",
        "MAM",
        "JJAS",
        "ON",
    ]

    return pd.Series(
        np.select(
            conditions,
            choices,
            default="unknown",
        ),
        index=month.index,
        dtype="object",
    )


def _seasonal_category(
    ratio: pd.Series,
) -> pd.Series:

    conditions = [
        ratio.isna(),
        ratio < 0.50,
        ratio < 1.00,
        ratio < 2.00,
        ratio >= 2.00,
    ]

    choices = [
        "insufficient",
        "low",
        "normal",
        "elevated",
        "high",
    ]

    return pd.Series(
        np.select(
            conditions,
            choices,
            default="insufficient",
        ),
        index=ratio.index,
        dtype="object",
    )


def build_seasonality_features(
    events: pd.DataFrame,
) -> pd.DataFrame:

    validate_seasonality_input(events)

    df = events[
        ["event_id", "start_time"]
    ].copy()

    df["event_timestamp"] = pd.to_datetime(
        df["start_time"],
        errors="coerce",
    )

    df = df.sort_values(
        ["event_timestamp", "event_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    ts = df["event_timestamp"]

    df["event_month"] = (
        ts.dt.month.astype(np.int16)
    )

    df["event_quarter"] = (
        ts.dt.quarter.astype(np.int8)
    )

    df["event_day_of_year"] = (
        ts.dt.dayofyear.astype(np.int16)
    )

    df["season"] = _assign_season(
        df["event_month"]
    )

    df["seasonal_period"] = _assign_seasonal_period(
        df["event_month"]
    )

    n = len(df)

    months = df[
        "event_month"
    ].to_numpy()

    seasons = df[
        "season"
    ].to_numpy()

    # ---------------------------------------------------------
    # STRICTLY-BEFORE MONTH COUNTS
    # ---------------------------------------------------------

    month_indicator = np.zeros(
        (n, 12),
        dtype=np.int64,
    )

    rows = np.arange(n)

    month_indicator[
        rows,
        months - 1,
    ] = 1

    cumulative_month_counts = np.cumsum(
        month_indicator,
        axis=0,
    )

    month_historical_count = (
        cumulative_month_counts[
            rows,
            months - 1,
        ]
        - 1
    )

    # ---------------------------------------------------------
    # STRICTLY-BEFORE SEASON COUNTS
    # ---------------------------------------------------------

    season_to_code = {
        "winter": 0,
        "pre_monsoon": 1,
        "monsoon": 2,
        "post_monsoon": 3,
        "unknown": 4,
    }

    season_codes = np.array(
        [
            season_to_code.get(
                str(s),
                4,
            )
            for s in seasons
        ],
        dtype=np.int8,
    )

    season_indicator = np.zeros(
        (n, 5),
        dtype=np.int64,
    )

    season_indicator[
        rows,
        season_codes,
    ] = 1

    cumulative_season_counts = np.cumsum(
        season_indicator,
        axis=0,
    )

    seasonal_activity_count = (
        cumulative_season_counts[
            rows,
            season_codes,
        ]
        - 1
    )

    # ---------------------------------------------------------
    # HISTORICAL EVENT COUNT
    # ---------------------------------------------------------

    historical_event_count = np.arange(
        n,
        dtype=np.int64,
    )

    # ---------------------------------------------------------
    # SEASONAL RATIOS
    # ---------------------------------------------------------

    seasonal_activity_ratio = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    valid_history = (
        historical_event_count > 0
    )

    seasonal_activity_ratio[
        valid_history
    ] = (
        seasonal_activity_count[
            valid_history
        ]
        / historical_event_count[
            valid_history
        ]
    )

    seasonal_recurrence_count = (
        seasonal_activity_count.copy()
    )

    seasonal_recurrence_ratio = (
        seasonal_activity_ratio.copy()
    )

    # ---------------------------------------------------------
    # DISTINCT MONTHS SEEN BEFORE EACH EVENT
    # ---------------------------------------------------------

    month_seen = (
        cumulative_month_counts > 0
    )

    distinct_month_count = (
        month_seen.sum(axis=1)
    )

    # ---------------------------------------------------------
    # EXPECTED MONTHLY ACTIVITY
    # ---------------------------------------------------------

    month_expected_count = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    valid_expected = (
        (historical_event_count > 0)
        & (distinct_month_count > 0)
    )

    month_expected_count[
        valid_expected
    ] = (
        historical_event_count[
            valid_expected
        ]
        / distinct_month_count[
            valid_expected
        ]
    )

    # ---------------------------------------------------------
    # MONTH ACTIVITY RATIO
    # ---------------------------------------------------------

    month_activity_ratio = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    valid_ratio = (
        valid_expected
        & (month_expected_count > 0)
    )

    month_activity_ratio[
        valid_ratio
    ] = (
        month_historical_count[
            valid_ratio
        ]
        / month_expected_count[
            valid_ratio
        ]
    )

    # ---------------------------------------------------------
    # OUTPUT
    # ---------------------------------------------------------

    output = pd.DataFrame(
        {
            "event_id": df[
                "event_id"
            ].to_numpy(),

            "event_timestamp": df[
                "event_timestamp"
            ].to_numpy(),

            "event_month": df[
                "event_month"
            ].to_numpy(),

            "event_quarter": df[
                "event_quarter"
            ].to_numpy(),

            "event_day_of_year": df[
                "event_day_of_year"
            ].to_numpy(),

            "season": df[
                "season"
            ].to_numpy(),

            "seasonal_period": df[
                "seasonal_period"
            ].to_numpy(),

            "seasonal_activity_count":
                seasonal_activity_count,

            "seasonal_activity_ratio":
                seasonal_activity_ratio,

            "seasonal_recurrence_count":
                seasonal_recurrence_count,

            "seasonal_recurrence_ratio":
                seasonal_recurrence_ratio,

            "month_historical_count":
                month_historical_count,

            "month_expected_count":
                month_expected_count,

            "month_activity_ratio":
                month_activity_ratio,
        }
    )

    output[
        "seasonal_activity_category"
    ] = _seasonal_category(
        output[
            "month_activity_ratio"
        ]
    )

    return output[
        OUTPUT_COLUMNS
    ].copy()


def build_seasonal_summary(
    seasonality: pd.DataFrame,
) -> pd.DataFrame:

    validate_seasonality_output(
        seasonality
    )

    summary = (
        seasonality
        .groupby(
            "season",
            dropna=False,
        )
        .agg(
            event_count=(
                "event_id",
                "count",
            ),

            mean_activity_ratio=(
                "seasonal_activity_ratio",
                "mean",
            ),

            mean_month_activity_ratio=(
                "month_activity_ratio",
                "mean",
            ),
        )
        .reset_index()
    )

    summary[
        "event_ratio"
    ] = (
        summary["event_count"]
        / len(seasonality)
    )

    return summary.sort_values(
        "event_count",
        ascending=False,
    ).reset_index(drop=True)


def validate_seasonality_output(
    output: pd.DataFrame,
) -> None:

    if not isinstance(
        output,
        pd.DataFrame,
    ):
        raise TypeError(
            "Output must be a pandas DataFrame."
        )

    missing = [
        c
        for c in OUTPUT_COLUMNS
        if c not in output.columns
    ]

    if missing:
        raise ValueError(
            f"Missing output columns: {missing}"
        )

    if output.empty:
        raise ValueError(
            "Seasonality output is empty."
        )

    if output[
        "event_id"
    ].duplicated().any():

        raise ValueError(
            "event_id must be unique."
        )

    valid_seasons = {
        "winter",
        "pre_monsoon",
        "monsoon",
        "post_monsoon",
        "unknown",
    }

    actual_seasons = set(
        output[
            "season"
        ].dropna().unique()
    )

    if not actual_seasons.issubset(
        valid_seasons
    ):
        raise ValueError(
            "Invalid season values."
        )

    valid_periods = {
        "DJF",
        "MAM",
        "JJAS",
        "ON",
        "unknown",
    }

    actual_periods = set(
        output[
            "seasonal_period"
        ].dropna().unique()
    )

    if not actual_periods.issubset(
        valid_periods
    ):
        raise ValueError(
            "Invalid seasonal period values."
        )

    count_columns = [
        "seasonal_activity_count",
        "seasonal_recurrence_count",
        "month_historical_count",
    ]

    for column in count_columns:

        if (
            output[column] < 0
        ).any():

            raise ValueError(
                f"{column} cannot be negative."
            )

    ratio_columns = [
        "seasonal_activity_ratio",
        "seasonal_recurrence_ratio",
        "month_activity_ratio",
    ]

    for column in ratio_columns:

        values = output[
            column
        ].dropna()

        if (
            values < 0
        ).any():

            raise ValueError(
                f"{column} cannot be negative."
            )

    if (
        output[
            "month_expected_count"
        ].dropna()
        < 0
    ).any():

        raise ValueError(
            "month_expected_count cannot be negative."
        )

    valid_categories = {
        "low",
        "normal",
        "elevated",
        "high",
        "insufficient",
    }

    actual_categories = set(
        output[
            "seasonal_activity_category"
        ]
        .dropna()
        .unique()
    )

    if not actual_categories.issubset(
        valid_categories
    ):
        raise ValueError(
            "Invalid seasonal activity categories."
        )