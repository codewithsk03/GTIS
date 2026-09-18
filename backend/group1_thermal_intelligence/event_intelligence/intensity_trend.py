import pandas as pd
import numpy as np


def calculate_intensity_trend(
    candidate_events: pd.DataFrame
) -> pd.DataFrame:

    required_columns = [
        "event_id",
        "time_window",
        "mean_frp",
        "max_frp",
    ]

    missing = [
        c for c in required_columns
        if c not in candidate_events.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = candidate_events[
        required_columns
    ].copy()

    df["time_window"] = pd.to_datetime(
        df["time_window"],
        errors="coerce"
    )

    df["mean_frp"] = pd.to_numeric(
        df["mean_frp"],
        errors="coerce"
    )

    df["max_frp"] = pd.to_numeric(
        df["max_frp"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "event_id",
            "time_window",
            "mean_frp",
            "max_frp"
        ]
    )

    # Sort chronologically
    df = df.sort_values(
        ["event_id", "time_window"]
    )

    # Number of time windows per event
    grouped = df.groupby("event_id", sort=False)

    first_frp = grouped["mean_frp"].transform("first")
    last_frp = grouped["mean_frp"].transform("last")

    window_count = grouped["time_window"].transform("count")

    # Event-level first/last values
    event_features = pd.DataFrame({
        "event_id": df["event_id"].drop_duplicates()
    }).set_index("event_id")

    event_features["trend_window_count"] = (
        grouped["time_window"].count()
    )

    event_features["first_frp"] = (
        grouped["mean_frp"].first()
    )

    event_features["last_frp"] = (
        grouped["mean_frp"].last()
    )

    event_features["frp_change"] = (
        event_features["last_frp"]
        - event_features["first_frp"]
    )

    event_features["frp_percentage_change"] = np.where(
        event_features["first_frp"] > 0,
        (
            event_features["frp_change"]
            / event_features["first_frp"]
        ) * 100,
        0.0
    )

    event_features["frp_std"] = (
        grouped["mean_frp"]
        .std(ddof=0)
        .fillna(0.0)
    )

    # Calculate slope using covariance / variance.
    # This avoids groupby.apply().
    df["time_minutes"] = (
        df["time_window"]
        - df.groupby("event_id")["time_window"]
        .transform("first")
    ).dt.total_seconds() / 60.0

    df["time_frp"] = (
        df["time_minutes"]
        * df["mean_frp"]
    )

    grouped_time = df.groupby(
        "event_id",
        sort=False
    )

    sum_time = grouped_time["time_minutes"].sum()
    sum_frp = grouped_time["mean_frp"].sum()
    sum_time_frp = grouped_time["time_frp"].sum()
    df["time_minutes_squared"] = (
    df["time_minutes"] ** 2
    )

    sum_time_squared = (
    df.groupby("event_id", sort=False)[
        "time_minutes_squared"
    ].sum()
    )

    n = grouped_time["mean_frp"].count()

    numerator = (
        n * sum_time_frp
        - sum_time * sum_frp
    )

    denominator = (
        n * sum_time_squared
        - sum_time ** 2
    )

    event_features["frp_trend_slope"] = (
        numerator
        / denominator.replace(0, np.nan)
    )

    # Single-window events
    single_window = (
        event_features["trend_window_count"] < 2
    )

    event_features.loc[
        single_window,
        "frp_trend_slope"
    ] = np.nan

    event_features.loc[
        single_window,
        "frp_change"
    ] = 0.0

    event_features.loc[
        single_window,
        "frp_percentage_change"
    ] = 0.0

    # Trend direction
    slope = event_features["frp_trend_slope"]

    event_features["trend_direction"] = np.select(
        [
            single_window,
            slope > 0.01,
            slope < -0.01
        ],
        [
            "not_available",
            "increasing",
            "decreasing"
        ],
        default="stable"
    )

    return event_features.reset_index()