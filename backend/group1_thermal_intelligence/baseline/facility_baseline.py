from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


REQUIRED_EVENT_COLUMNS = [
    "event_id",
    "start_time",
    "mean_frp",
]

OUTPUT_COLUMNS = [
    "event_id",
    "facility_id",
    "facility_baseline_available",
    "facility_historical_event_count",
    "facility_historical_frp_mean",
    "facility_historical_frp_median",
    "facility_historical_frp_std",
    "facility_historical_frp_min",
    "facility_historical_frp_max",
    "facility_historical_frp_p25",
    "facility_historical_frp_p75",
    "facility_historical_frp_p90",
    "facility_historical_frp_p95",
    "facility_historical_frp_cv",
]


def validate_facility_baseline_input(
    events: pd.DataFrame,
) -> bool:
    """
    Validate event-level input.

    Facility mapping is optional at this stage because verified
    facility context is supplied by Group 2.
    """

    if not isinstance(events, pd.DataFrame):
        raise TypeError(
            "events must be a pandas DataFrame."
        )

    missing = [
        col
        for col in REQUIRED_EVENT_COLUMNS
        if col not in events.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if len(events) == 0:
        raise ValueError(
            "events dataframe is empty."
        )

    return True


def validate_facility_baseline_output(
    output: pd.DataFrame,
) -> bool:
    """
    Validate facility baseline output.
    """

    if not isinstance(output, pd.DataFrame):
        raise TypeError(
            "output must be a pandas DataFrame."
        )

    missing = [
        col
        for col in OUTPUT_COLUMNS
        if col not in output.columns
    ]

    if missing:
        raise ValueError(
            f"Missing output columns: {missing}"
        )

    if output["event_id"].isna().any():
        raise ValueError(
            "event_id contains missing values."
        )

    if output["event_id"].duplicated().any():
        raise ValueError(
            "event_id must be unique."
        )

    if (
        output["facility_baseline_available"]
        .dtype != bool
    ):
        raise ValueError(
            "facility_baseline_available must be boolean."
        )

    available = output[
        "facility_baseline_available"
    ]

    for col in [
        "facility_historical_event_count",
        "facility_historical_frp_mean",
        "facility_historical_frp_median",
        "facility_historical_frp_std",
        "facility_historical_frp_min",
        "facility_historical_frp_max",
        "facility_historical_frp_p25",
        "facility_historical_frp_p75",
        "facility_historical_frp_p90",
        "facility_historical_frp_p95",
        "facility_historical_frp_cv",
    ]:

        values = pd.to_numeric(
            output[col],
            errors="coerce",
        )

        invalid = (
            available
            & values.isna()
        )

        if invalid.any():
            raise ValueError(
                f"{col} contains missing values "
                "for available facility baselines."
            )

    return True


def _empty_output(
    event_ids: pd.Series,
) -> pd.DataFrame:
    """
    Create an empty/unavailable facility baseline.

    Used when verified facility mapping is not yet available.
    """

    output = pd.DataFrame(
        {
            "event_id": event_ids.to_numpy(
                copy=True
            ),
            "facility_id": pd.Series(
                [pd.NA] * len(event_ids),
                dtype="string",
            ),
            "facility_baseline_available": False,
            "facility_historical_event_count": 0,
            "facility_historical_frp_mean": np.nan,
            "facility_historical_frp_median": np.nan,
            "facility_historical_frp_std": np.nan,
            "facility_historical_frp_min": np.nan,
            "facility_historical_frp_max": np.nan,
            "facility_historical_frp_p25": np.nan,
            "facility_historical_frp75": np.nan,
            "facility_historical_frp_p90": np.nan,
            "facility_historical_frp_p95": np.nan,
            "facility_historical_frp_cv": np.nan,
        }
    )

    # Correct column name after construction.
    output.rename(
        columns={
            "facility_historical_frp75":
                "facility_historical_frp_p75"
        },
        inplace=True,
    )

    output = output[OUTPUT_COLUMNS]

    return output


def _calculate_facility_history(
    events: pd.DataFrame,
    facility_column: str,
    history_window_days: Optional[int],
) -> pd.DataFrame:
    """
    Calculate strict-before historical facility statistics.

    Only events occurring before the current event are used.
    """

    working = events.copy()

    working["_timestamp"] = pd.to_datetime(
        working["start_time"],
        errors="coerce",
        utc=True,
    )

    working["_frp"] = pd.to_numeric(
        working["mean_frp"],
        errors="coerce",
    )

    working["_facility"] = (
        working[facility_column]
        .astype("string")
        .str.strip()
    )

    valid = (
        working["_facility"].notna()
        & working["_timestamp"].notna()
    )

    working = working[valid].copy()

    if len(working) == 0:
        return pd.DataFrame(
            columns=OUTPUT_COLUMNS
        )

    working = working.sort_values(
        [
            "_facility",
            "_timestamp",
            "event_id",
        ]
    ).reset_index(drop=True)

    rows = []

    for facility_id, group in working.groupby(
        "_facility",
        sort=False,
    ):

        group = group.reset_index(
            drop=True
        )

        timestamps = (
            group["_timestamp"]
            .astype("int64")
            .to_numpy()
        )

        frp_values = (
            group["_frp"]
            .to_numpy(dtype=float)
        )

        for idx in range(len(group)):

            current_time = timestamps[idx]

            left = 0

            if history_window_days is not None:

                window_ns = (
                    history_window_days
                    * 24
                    * 60
                    * 60
                    * 1_000_000_000
                )

                left = np.searchsorted(
                    timestamps,
                    current_time - window_ns,
                    side="left",
                )

            right = np.searchsorted(
                timestamps,
                current_time,
                side="left",
            )

            historical_frp = frp_values[
                left:right
            ]

            historical_frp = historical_frp[
                np.isfinite(historical_frp)
            ]

            if len(historical_frp) == 0:

                rows.append(
                    {
                        "event_id":
                            group.loc[idx, "event_id"],
                        "facility_id":
                            facility_id,
                        "facility_baseline_available":
                            False,
                        "facility_historical_event_count":
                            0,
                        "facility_historical_frp_mean":
                            np.nan,
                        "facility_historical_frp_median":
                            np.nan,
                        "facility_historical_frp_std":
                            np.nan,
                        "facility_historical_frp_min":
                            np.nan,
                        "facility_historical_frp_max":
                            np.nan,
                        "facility_historical_frp_p25":
                            np.nan,
                        "facility_historical_frp_p75":
                            np.nan,
                        "facility_historical_frp_p90":
                            np.nan,
                        "facility_historical_frp_p95":
                            np.nan,
                        "facility_historical_frp_cv":
                            np.nan,
                    }
                )

                continue

            mean_value = float(
                np.mean(historical_frp)
            )

            std_value = float(
                np.std(
                    historical_frp,
                    ddof=0,
                )
            )

            if mean_value > 0:

                cv_value = (
                    std_value / mean_value
                )

            else:

                cv_value = np.nan

            rows.append(
                {
                    "event_id":
                        group.loc[idx, "event_id"],
                    "facility_id":
                        facility_id,
                    "facility_baseline_available":
                        True,
                    "facility_historical_event_count":
                        int(len(historical_frp)),
                    "facility_historical_frp_mean":
                        mean_value,
                    "facility_historical_frp_median":
                        float(
                            np.median(
                                historical_frp
                            )
                        ),
                    "facility_historical_frp_std":
                        std_value,
                    "facility_historical_frp_min":
                        float(
                            np.min(
                                historical_frp
                            )
                        ),
                    "facility_historical_frp_max":
                        float(
                            np.max(
                                historical_frp
                            )
                        ),
                    "facility_historical_frp_p25":
                        float(
                            np.percentile(
                                historical_frp,
                                25,
                            )
                        ),
                    "facility_historical_frp_p75":
                        float(
                            np.percentile(
                                historical_frp,
                                75,
                            )
                        ),
                    "facility_historical_frp_p90":
                        float(
                            np.percentile(
                                historical_frp,
                                90,
                            )
                        ),
                    "facility_historical_frp_p95":
                        float(
                            np.percentile(
                                historical_frp,
                                95,
                            )
                        ),
                    "facility_historical_frp_cv":
                        float(cv_value)
                        if np.isfinite(cv_value)
                        else np.nan,
                }
            )

    return pd.DataFrame(
        rows,
        columns=OUTPUT_COLUMNS,
    )


def build_facility_baseline(
    events: pd.DataFrame,
    facility_column: Optional[str] = None,
    history_window_days: Optional[int] = None,
) -> pd.DataFrame:
    """
    Build facility-level historical baseline.

    Parameters
    ----------
    events:
        Event dataframe containing event_id, start_time and mean_frp.

    facility_column:
        Name of a VERIFIED facility identifier column.

        If None, no facility attribution is assumed and the
        function returns an unavailable facility baseline.

    history_window_days:
        Optional historical lookback window.

    Notes
    -----
    Facility IDs must come from a verified external/context
    mapping, such as Group 2 industrial intelligence.

    This function deliberately does not infer facility IDs
    from geographic proximity.
    """

    validate_facility_baseline_input(
        events
    )

    if history_window_days is not None:

        if history_window_days <= 0:
            raise ValueError(
                "history_window_days must be > 0."
            )

    # ---------------------------------------------------------
    # No verified facility mapping available.
    # ---------------------------------------------------------

    if facility_column is None:

        output = _empty_output(
            events["event_id"]
        )

        validate_facility_baseline_output(
            output
        )

        return output

    # ---------------------------------------------------------
    # Verified facility mapping supplied.
    # ---------------------------------------------------------

    if facility_column not in events.columns:

        raise ValueError(
            f"Facility column '{facility_column}' "
            "does not exist in events."
        )

    output = _calculate_facility_history(
        events=events,
        facility_column=facility_column,
        history_window_days=history_window_days,
    )

    # Events without valid facility mapping must still
    # remain present in the output.

    if len(output) < len(events):

        existing_ids = set(
            output["event_id"]
        )

        missing_events = events[
            ~events["event_id"].isin(
                existing_ids
            )
        ][["event_id"]].copy()

        missing_output = _empty_output(
            missing_events["event_id"]
        )

        output = pd.concat(
            [
                output,
                missing_output,
            ],
            ignore_index=True,
        )

    # Restore original event order.
    order = pd.Series(
        np.arange(len(events)),
        index=events["event_id"],
    )

    output["_order"] = (
        output["event_id"]
        .map(order)
    )

    output = (
        output.sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    output = output[OUTPUT_COLUMNS]

    validate_facility_baseline_output(
        output
    )

    return output


def summarize_facility_baseline(
    output: pd.DataFrame,
) -> dict:
    """
    Return facility baseline summary statistics.
    """

    validate_facility_baseline_output(
        output
    )

    available = output[
        "facility_baseline_available"
    ]

    return {
        "total_events": int(len(output)),
        "facility_baseline_available_events":
            int(available.sum()),
        "facility_baseline_unavailable_events":
            int((~available).sum()),
        "unique_facilities":
            int(
                output.loc[
                    available,
                    "facility_id",
                ].nunique()
            ),
        "mean_historical_event_count":
            float(
                output.loc[
                    available,
                    "facility_historical_event_count",
                ].mean()
            )
            if available.any()
            else np.nan,
    }