import pandas as pd


def build_event_lifecycle(
    candidate_events: pd.DataFrame
) -> pd.DataFrame:
    """
    Build lifecycle-level information for every thermal event.
    """

    required_columns = [
        "event_id",
        "time_window",
        "mean_latitude",
        "mean_longitude",
        "observation_count",
        "mean_frp",
        "max_frp",
    ]

    for column in required_columns:
        if column not in candidate_events.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    df = candidate_events.copy()

    df["time_window"] = pd.to_datetime(
        df["time_window"],
        errors="coerce"
    )

    if df["time_window"].isna().any():
        raise ValueError(
            "Invalid time_window values found."
        )

    lifecycle = (
        df.groupby("event_id")
        .agg(
            start_time=(
                "time_window",
                "min"
            ),
            end_time=(
                "time_window",
                "max"
            ),
            candidate_count=(
                "event_id",
                "size"
            ),
            observation_count=(
                "observation_count",
                "sum"
            ),
            mean_latitude=(
                "mean_latitude",
                "mean"
            ),
            mean_longitude=(
                "mean_longitude",
                "mean"
            ),
            max_frp=(
                "max_frp",
                "max"
            ),
            mean_frp=(
                "mean_frp",
                "mean"
            ),
        )
        .reset_index()
    )

    # Duration in minutes
    lifecycle["duration_minutes"] = (
        (
            lifecycle["end_time"]
            - lifecycle["start_time"]
        )
        .dt.total_seconds()
        / 60
    )

    # A single-window event has zero observed gap
    # between its start and end windows.
    lifecycle["duration_minutes"] = (
        lifecycle["duration_minutes"]
        .clip(lower=0)
    )

    return lifecycle