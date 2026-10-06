from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "flare_id",
    "Year",
    "Flaring Vol (million m3)",
]


OUTPUT_COLUMNS = [
    "flare_id",
    "flare_first_year",
    "flare_last_year",
    "flare_year_count",
    "flare_calendar_span_years",
    "flare_active_year_count",
    "flare_active_year_ratio",
    "flare_year_continuity_ratio",
    "flare_total_volume_million_m3",
    "flare_mean_annual_volume_million_m3",
    "flare_median_annual_volume_million_m3",
    "flare_max_annual_volume_million_m3",
    "flare_std_annual_volume_million_m3",
    "flare_cv_annual_volume",
    "flare_recent_years",
    "flare_recent_active_years",
    "flare_recent_activity_ratio",
    "flare_recent_volume_million_m3",
    "flare_recent_vs_historical_ratio",
    "flare_temporal_persistence_score",
    "flare_temporal_category",
]


def validate_temporal_input(
    df: pd.DataFrame,
) -> bool:

    if not isinstance(
        df,
        pd.DataFrame,
    ):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    missing = [
        col
        for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if len(df) == 0:
        raise ValueError(
            "Input dataframe is empty."
        )

    return True


def validate_temporal_output(
    df: pd.DataFrame,
) -> bool:

    if not isinstance(
        df,
        pd.DataFrame,
    ):
        raise TypeError(
            "Output must be a pandas DataFrame."
        )

    missing = [
        col
        for col in OUTPUT_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing output columns: {missing}"
        )

    if len(df) == 0:
        raise ValueError(
            "Output dataframe is empty."
        )

    if df["flare_id"].isna().any():
        raise ValueError(
            "flare_id contains missing values."
        )

    if df["flare_id"].duplicated().any():
        raise ValueError(
            "flare_id must be unique."
        )

    score = pd.to_numeric(
        df[
            "flare_temporal_persistence_score"
        ],
        errors="coerce",
    )

    invalid_score = (
        score.notna()
        & (
            (score < 0)
            | (score > 1)
        )
    )

    if invalid_score.any():
        raise ValueError(
            "flare_temporal_persistence_score "
            "must be between 0 and 1."
        )

    continuity = pd.to_numeric(
        df[
            "flare_year_continuity_ratio"
        ],
        errors="coerce",
    )

    invalid_continuity = (
        continuity.notna()
        & (
            (continuity < 0)
            | (continuity > 1)
        )
    )

    if invalid_continuity.any():
        raise ValueError(
            "flare_year_continuity_ratio "
            "must be between 0 and 1."
        )

    return True


def _safe_numeric(
    series: pd.Series,
) -> pd.Series:

    return pd.to_numeric(
        series,
        errors="coerce",
    )


def _coefficient_of_variation(
    mean_value: float,
    std_value: float,
) -> float:

    if not np.isfinite(
        mean_value
    ):
        return np.nan

    if mean_value <= 0:
        return np.nan

    if not np.isfinite(
        std_value
    ):
        return np.nan

    return float(
        std_value / mean_value
    )


def _build_single_flare_temporal_record(
    flare_id,
    group: pd.DataFrame,
    recent_years: int,
) -> dict:

    years = _safe_numeric(
        group["Year"]
    )

    volumes = _safe_numeric(
        group[
            "Flaring Vol (million m3)"
        ]
    )

    temp = pd.DataFrame(
        {
            "year": years,
            "volume": volumes,
        }
    )

    temp = temp.dropna(
        subset=["year"]
    ).copy()

    if len(temp) == 0:

        return {
            "flare_id": flare_id,
            "flare_first_year": pd.NA,
            "flare_last_year": pd.NA,
            "flare_year_count": 0,
            "flare_calendar_span_years": 0,
            "flare_active_year_count": 0,
            "flare_active_year_ratio": np.nan,
            "flare_year_continuity_ratio": np.nan,
            "flare_total_volume_million_m3": np.nan,
            "flare_mean_annual_volume_million_m3": np.nan,
            "flare_median_annual_volume_million_m3": np.nan,
            "flare_max_annual_volume_million_m3": np.nan,
            "flare_std_annual_volume_million_m3": np.nan,
            "flare_cv_annual_volume": np.nan,
            "flare_recent_years": 0,
            "flare_recent_active_years": 0,
            "flare_recent_activity_ratio": np.nan,
            "flare_recent_volume_million_m3": np.nan,
            "flare_recent_vs_historical_ratio": np.nan,
            "flare_temporal_persistence_score": 0.0,
            "flare_temporal_category": "insufficient",
        }

    temp["year"] = (
        temp["year"]
        .astype(int)
    )

    # Multiple records for the same flare
    # source/year are aggregated.
    annual = (
        temp.groupby(
            "year",
            as_index=False,
        )["volume"]
        .sum(min_count=1)
    )

    annual = (
        annual
        .sort_values("year")
        .reset_index(drop=True)
    )

    first_year = int(
        annual["year"].min()
    )

    last_year = int(
        annual["year"].max()
    )

    # Number of years actually present
    observed_year_count = int(
        len(annual)
    )

    # Continuous calendar span
    calendar_span_years = int(
        last_year
        - first_year
        + 1
    )

    valid_volume = annual[
        annual["volume"].notna()
        & np.isfinite(
            annual["volume"]
        )
    ].copy()

    active = valid_volume[
        valid_volume["volume"] > 0
    ].copy()

    active_year_count = int(
        len(active)
    )

    active_year_ratio = (
        active_year_count
        / observed_year_count
        if observed_year_count > 0
        else np.nan
    )

    # Measures active-year coverage against the
    # complete calendar span.
    year_continuity_ratio = (
        active_year_count
        / calendar_span_years
        if calendar_span_years > 0
        else np.nan
    )

    # ---------------------------------------------------------
    # Historical volume statistics
    # ---------------------------------------------------------

    if len(valid_volume) > 0:

        total_volume = float(
            valid_volume[
                "volume"
            ].sum()
        )

        mean_volume = float(
            valid_volume[
                "volume"
            ].mean()
        )

        median_volume = float(
            valid_volume[
                "volume"
            ].median()
        )

        max_volume = float(
            valid_volume[
                "volume"
            ].max()
        )

        std_volume = float(
            valid_volume[
                "volume"
            ].std(
                ddof=0
            )
        )

        cv_volume = (
            _coefficient_of_variation(
                mean_volume,
                std_volume,
            )
        )

    else:

        total_volume = np.nan
        mean_volume = np.nan
        median_volume = np.nan
        max_volume = np.nan
        std_volume = np.nan
        cv_volume = np.nan

    # ---------------------------------------------------------
    # Recent activity
    # ---------------------------------------------------------

    recent_start_year = (
        last_year
        - recent_years
        + 1
    )

    recent = annual[
        annual["year"]
        >= recent_start_year
    ].copy()

    recent_active = recent[
        recent["volume"].notna()
        & np.isfinite(
            recent["volume"]
        )
        & (
            recent["volume"] > 0
        )
    ]

    recent_observed_years = int(
        len(recent)
    )

    recent_active_years = int(
        len(recent_active)
    )

    # Use the requested recent calendar
    # window as denominator.
    recent_window_span = int(
        min(
            recent_years,
            calendar_span_years,
        )
    )

    recent_activity_ratio = (
        recent_active_years
        / recent_window_span
        if recent_window_span > 0
        else np.nan
    )

    if len(recent_active) > 0:

        recent_volume = float(
            recent_active[
                "volume"
            ].sum()
        )

    else:

        recent_volume = 0.0

    # ---------------------------------------------------------
    # Recent vs historical
    # ---------------------------------------------------------

    if (
        np.isfinite(
            recent_volume
        )
        and np.isfinite(
            total_volume
        )
        and total_volume > 0
    ):

        recent_vs_historical_ratio = float(
            recent_volume
            / total_volume
        )

    else:

        recent_vs_historical_ratio = np.nan

    # ---------------------------------------------------------
    # Temporal persistence score
    # ---------------------------------------------------------

    if calendar_span_years < 2:

        persistence_score = 0.0

        temporal_category = (
            "insufficient"
        )

    else:

        # Continuity is deliberately based on
        # the complete calendar span.
        continuity_score = float(
            np.clip(
                year_continuity_ratio,
                0.0,
                1.0,
            )
        )

        recent_score = (
            float(
                np.clip(
                    recent_activity_ratio,
                    0.0,
                    1.0,
                )
            )
            if np.isfinite(
                recent_activity_ratio
            )
            else 0.0
        )

        persistence_score = (
            0.70
            * continuity_score
            + 0.30
            * recent_score
        )

        persistence_score = float(
            np.clip(
                persistence_score,
                0.0,
                1.0,
            )
        )

        if persistence_score >= 0.75:

            temporal_category = (
                "persistent"
            )

        elif persistence_score >= 0.40:

            temporal_category = (
                "intermittent"
            )

        else:

            temporal_category = (
                "limited"
            )

    return {
        "flare_id": flare_id,
        "flare_first_year": first_year,
        "flare_last_year": last_year,
        "flare_year_count":
            observed_year_count,
        "flare_calendar_span_years":
            calendar_span_years,
        "flare_active_year_count":
            active_year_count,
        "flare_active_year_ratio":
            active_year_ratio,
        "flare_year_continuity_ratio":
            year_continuity_ratio,
        "flare_total_volume_million_m3":
            total_volume,
        "flare_mean_annual_volume_million_m3":
            mean_volume,
        "flare_median_annual_volume_million_m3":
            median_volume,
        "flare_max_annual_volume_million_m3":
            max_volume,
        "flare_std_annual_volume_million_m3":
            std_volume,
        "flare_cv_annual_volume":
            cv_volume,
        "flare_recent_years":
            recent_observed_years,
        "flare_recent_active_years":
            recent_active_years,
        "flare_recent_activity_ratio":
            recent_activity_ratio,
        "flare_recent_volume_million_m3":
            recent_volume,
        "flare_recent_vs_historical_ratio":
            recent_vs_historical_ratio,
        "flare_temporal_persistence_score":
            persistence_score,
        "flare_temporal_category":
            temporal_category,
    }


def build_flare_temporal_analysis(
    flare_records: pd.DataFrame,
    recent_years: int = 3,
) -> pd.DataFrame:

    validate_temporal_input(
        flare_records
    )

    if recent_years < 1:

        raise ValueError(
            "recent_years must be >= 1."
        )

    records = flare_records.copy()

    records["Year"] = _safe_numeric(
        records["Year"]
    )

    records[
        "Flaring Vol (million m3)"
    ] = _safe_numeric(
        records[
            "Flaring Vol (million m3)"
        ]
    )

    records = records[
        records["Year"].notna()
    ].copy()

    if len(records) == 0:

        raise ValueError(
            "No valid Year values found."
        )

    results = []

    for flare_id, group in records.groupby(
        "flare_id",
        sort=False,
    ):

        result = (
            _build_single_flare_temporal_record(
                flare_id=flare_id,
                group=group,
                recent_years=recent_years,
            )
        )

        results.append(
            result
        )

    output = pd.DataFrame(
        results,
        columns=OUTPUT_COLUMNS,
    )

    output = (
        output
        .sort_values("flare_id")
        .reset_index(drop=True)
    )

    validate_temporal_output(
        output
    )

    return output


def summarize_flare_temporal_analysis(
    df: pd.DataFrame,
) -> dict:

    validate_temporal_output(
        df
    )

    category_counts = (
        df[
            "flare_temporal_category"
        ]
        .value_counts(
            dropna=False
        )
        .to_dict()
    )

    score = pd.to_numeric(
        df[
            "flare_temporal_persistence_score"
        ],
        errors="coerce",
    )

    continuity = pd.to_numeric(
        df[
            "flare_year_continuity_ratio"
        ],
        errors="coerce",
    )

    return {
        "total_flare_sources":
            int(len(df)),

        "persistent_sources":
            int(
                (
                    df[
                        "flare_temporal_category"
                    ]
                    == "persistent"
                ).sum()
            ),

        "intermittent_sources":
            int(
                (
                    df[
                        "flare_temporal_category"
                    ]
                    == "intermittent"
                ).sum()
            ),

        "limited_sources":
            int(
                (
                    df[
                        "flare_temporal_category"
                    ]
                    == "limited"
                ).sum()
            ),

        "insufficient_sources":
            int(
                (
                    df[
                        "flare_temporal_category"
                    ]
                    == "insufficient"
                ).sum()
            ),

        "mean_persistence_score":
            (
                float(
                    score.mean()
                )
                if score.notna().any()
                else np.nan
            ),

        "median_persistence_score":
            (
                float(
                    score.median()
                )
                if score.notna().any()
                else np.nan
            ),

        "mean_year_continuity_ratio":
            (
                float(
                    continuity.mean()
                )
                if continuity.notna().any()
                else np.nan
            ),

        "median_year_continuity_ratio":
            (
                float(
                    continuity.median()
                )
                if continuity.notna().any()
                else np.nan
            ),

        "category_counts":
            category_counts,
    }