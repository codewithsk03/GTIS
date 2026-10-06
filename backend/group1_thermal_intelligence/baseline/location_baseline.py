from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "event_id",
    "mean_latitude",
    "mean_longitude",
    "mean_frp",
    "start_time",
}


OUTPUT_COLUMNS = [
    "event_id",
    "location_key",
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
]


def validate_location_baseline_input(events: pd.DataFrame) -> None:
    """
    Validate input event-level dataframe.
    """
    missing = REQUIRED_COLUMNS - set(events.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if events.empty:
        raise ValueError("Input dataframe is empty.")

    if events["event_id"].isna().any():
        raise ValueError("event_id contains missing values.")

    if events["mean_latitude"].isna().any():
        raise ValueError("mean_latitude contains missing values.")

    if events["mean_longitude"].isna().any():
        raise ValueError("mean_longitude contains missing values.")

    if events["start_time"].isna().any():
        raise ValueError("start_time contains missing values.")


def _build_location_key(
    latitude: pd.Series,
    longitude: pd.Series,
    precision: int = 2,
) -> pd.Series:
    """
    Build a deterministic spatial bucket.

    Precision=2 approximately groups locations at ~1 km scale
    depending on latitude.
    """
    lat = latitude.round(precision)
    lon = longitude.round(precision)

    return (
        lat.map(lambda x: f"{x:.{precision}f}")
        + "_"
        + lon.map(lambda x: f"{x:.{precision}f}")
    )


def build_location_baseline(
    events: pd.DataFrame,
    spatial_precision: int = 2,
    history_window_days: Optional[int] = None,
) -> pd.DataFrame:
    """
    Build historical thermal baseline for each spatial location.

    For every event, the baseline is calculated using events from
    the same spatial bucket that occurred strictly before the
    current event.

    Parameters
    ----------
    events:
        Event-level dataframe.

    spatial_precision:
        Decimal precision used for spatial bucketing.

    history_window_days:
        Optional historical lookback window.
        None = use all available historical events.

    Returns
    -------
    pd.DataFrame
        One baseline record per event.
    """

    validate_location_baseline_input(events)

    df = events[
        [
            "event_id",
            "mean_latitude",
            "mean_longitude",
            "mean_frp",
            "start_time",
        ]
    ].copy()

    df["start_time"] = pd.to_datetime(
        df["start_time"],
        errors="coerce",
    )

    if df["start_time"].isna().any():
        raise ValueError("Unable to parse start_time.")

    df["mean_frp"] = pd.to_numeric(
        df["mean_frp"],
        errors="coerce",
    )

    df["location_key"] = _build_location_key(
        df["mean_latitude"],
        df["mean_longitude"],
        precision=spatial_precision,
    )

    df = df.sort_values(
        ["location_key", "start_time", "event_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    results = []

    for location_key, group in df.groupby(
        "location_key",
        sort=False,
    ):
        group = group.reset_index(drop=True)

        times = group["start_time"].values
        frp = group["mean_frp"].to_numpy(dtype=float)

        for i in range(len(group)):
            current_time = times[i]

            # Strictly historical:
            # exclude current event and all events at same timestamp.
            history_end = np.searchsorted(
                times,
                current_time,
                side="left",
            )

            if history_end == 0:
                history = np.array([], dtype=float)
            else:
                history = frp[:history_end]

                if history_window_days is not None:
                    cutoff = (
                        pd.Timestamp(current_time)
                        - pd.Timedelta(days=history_window_days)
                    )

                    cutoff_idx = np.searchsorted(
                        times[:history_end],
                        cutoff.to_datetime64(),
                        side="left",
                    )

                    history = frp[
                        cutoff_idx:history_end
                    ]

            # Keep only finite FRP values.
            history = history[np.isfinite(history)]

            if len(history) == 0:
                row = {
                    "event_id": group.loc[i, "event_id"],
                    "location_key": location_key,
                    "baseline_event_count": 0,
                    "baseline_frp_mean": np.nan,
                    "baseline_frp_median": np.nan,
                    "baseline_frp_std": np.nan,
                    "baseline_frp_min": np.nan,
                    "baseline_frp_max": np.nan,
                    "baseline_frp_p25": np.nan,
                    "baseline_frp_p75": np.nan,
                    "baseline_frp_p90": np.nan,
                    "baseline_frp_p95": np.nan,
                    "baseline_frp_cv": np.nan,
                }

            else:
                mean_frp = float(np.mean(history))
                std_frp = float(
                    np.std(history, ddof=0)
                )

                if mean_frp > 0:
                    cv = std_frp / mean_frp
                else:
                    cv = np.nan

                row = {
                    "event_id": group.loc[i, "event_id"],
                    "location_key": location_key,
                    "baseline_event_count": int(len(history)),
                    "baseline_frp_mean": mean_frp,
                    "baseline_frp_median": float(
                        np.median(history)
                    ),
                    "baseline_frp_std": std_frp,
                    "baseline_frp_min": float(
                        np.min(history)
                    ),
                    "baseline_frp_max": float(
                        np.max(history)
                    ),
                    "baseline_frp_p25": float(
                        np.percentile(history, 25)
                    ),
                    "baseline_frp_p75": float(
                        np.percentile(history, 75)
                    ),
                    "baseline_frp_p90": float(
                        np.percentile(history, 90)
                    ),
                    "baseline_frp_p95": float(
                        np.percentile(history, 95)
                    ),
                    "baseline_frp_cv": cv,
                }

            results.append(row)

    output = pd.DataFrame(
        results,
        columns=OUTPUT_COLUMNS,
    )

    return output


def validate_location_baseline_output(
    output: pd.DataFrame,
    expected_rows: Optional[int] = None,
) -> None:
    """
    Validate location baseline output.
    """

    missing = set(OUTPUT_COLUMNS) - set(output.columns)

    if missing:
        raise ValueError(
            f"Missing output columns: {sorted(missing)}"
        )

    if expected_rows is not None:
        if len(output) != expected_rows:
            raise ValueError(
                f"Expected {expected_rows} rows, "
                f"got {len(output)}."
            )

    if output["event_id"].isna().any():
        raise ValueError(
            "Output event_id contains missing values."
        )

    if (output["baseline_event_count"] < 0).any():
        raise ValueError(
            "baseline_event_count contains negative values."
        )

    numeric_columns = [
        "baseline_frp_mean",
        "baseline_frp_median",
        "baseline_frp_std",
        "baseline_frp_min",
        "baseline_frp_max",
        "baseline_frp_p25",
        "baseline_frp_p75",
        "baseline_frp_p90",
        "baseline_frp_p95",
    ]

    for column in numeric_columns:
        values = output[column].dropna()

        if np.isinf(values).any():
            raise ValueError(
                f"{column} contains infinite values."
            )

    print("Location baseline output validation: PASS")