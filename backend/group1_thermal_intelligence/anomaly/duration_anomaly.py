from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "event_id",
    "duration_minutes",
]


OUTPUT_COLUMNS = [
    "event_id",
    "current_duration_minutes",
    "duration_extended",
    "duration_anomaly_score",
    "duration_anomaly_category",
]


def validate_input(data: pd.DataFrame) -> None:
    """Validate event-duration input."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if data["event_id"].isna().any():
        raise ValueError(
            "event_id contains missing values."
        )

    if data["event_id"].duplicated().any():
        raise ValueError(
            "event_id must be unique."
        )

    duration = pd.to_numeric(
        data["duration_minutes"],
        errors="coerce",
    )

    invalid = (
        duration.notna()
        & (
            ~np.isfinite(duration)
            | (duration < 0)
        )
    )

    if invalid.any():
        raise ValueError(
            "duration_minutes contains invalid values."
        )


def build_duration_anomaly(
    event_duration: pd.DataFrame,
    extended_duration_minutes: float = 30.0,
) -> pd.DataFrame:
    """
    Build duration-extension anomaly features.

    Dataset-specific finding:
    The current FIRMS event dataset contains only two
    duration states:

        0 minutes  -> normal observation span
        30 minutes -> extended observation span

    Therefore, statistical duration anomaly modelling is
    not meaningful for this dataset. The module instead
    exposes duration extension as a binary contextual signal.

    Parameters
    ----------
    event_duration:
        Event-duration dataframe.

    extended_duration_minutes:
        Duration considered extended. Default is 30 minutes,
        matching the observed maximum and only non-zero
        duration in the current dataset.
    """

    validate_input(event_duration)

    if not np.isfinite(
        extended_duration_minutes
    ):
        raise ValueError(
            "extended_duration_minutes must be finite."
        )

    if extended_duration_minutes <= 0:
        raise ValueError(
            "extended_duration_minutes must be > 0."
        )

    result = event_duration[
        [
            "event_id",
            "duration_minutes",
        ]
    ].copy()

    result["duration_minutes"] = pd.to_numeric(
        result["duration_minutes"],
        errors="coerce",
    )

    result = result.rename(
        columns={
            "duration_minutes":
                "current_duration_minutes"
        }
    )

    duration = result[
        "current_duration_minutes"
    ].to_numpy(dtype=np.float64)

    valid = np.isfinite(duration)

    extended = np.zeros(
        len(result),
        dtype=bool,
    )

    extended[valid] = (
        duration[valid]
        >= extended_duration_minutes
    )

    score = np.full(
        len(result),
        np.nan,
        dtype=np.float64,
    )

    score[valid] = extended[
        valid
    ].astype(np.float64)

    category = np.full(
        len(result),
        "insufficient",
        dtype=object,
    )

    category[
        valid & ~extended
    ] = "normal"

    category[
        valid & extended
    ] = "extended"

    result["duration_extended"] = extended

    result["duration_anomaly_score"] = score

    result["duration_anomaly_category"] = category

    result = result[
        OUTPUT_COLUMNS
    ]

    return result


def validate_output(
    result: pd.DataFrame,
    expected_rows: int | None = None,
) -> bool:
    """Validate duration anomaly output."""

    if not isinstance(
        result,
        pd.DataFrame,
    ):
        return False

    if list(result.columns) != OUTPUT_COLUMNS:
        return False

    if expected_rows is not None:
        if len(result) != expected_rows:
            return False

    if result["event_id"].isna().any():
        return False

    if result["event_id"].duplicated().any():
        return False

    score = result[
        "duration_anomaly_score"
    ]

    valid_score = score.notna()

    if (
        score[valid_score].lt(0).any()
        or score[valid_score].gt(1).any()
    ):
        return False

    expected_score = (
        result["duration_extended"]
        .astype(float)
    )

    if not np.allclose(
        score.fillna(-1).to_numpy(),
        expected_score.where(
            score.notna(),
            -1,
        ).to_numpy(),
    ):
        return False

    allowed_categories = {
        "normal",
        "extended",
        "insufficient",
    }

    if not set(
        result[
            "duration_anomaly_category"
        ].unique()
    ).issubset(
        allowed_categories
    ):
        return False

    return True