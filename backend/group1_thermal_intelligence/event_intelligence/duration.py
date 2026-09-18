import pandas as pd


def calculate_event_duration(event_lifecycle: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the duration of each thermal event in minutes.

    Parameters
    ----------
    event_lifecycle : pd.DataFrame
        Event lifecycle dataframe containing:
        event_id, start_time, end_time.

    Returns
    -------
    pd.DataFrame
        Copy of the input dataframe with duration_minutes added/updated.
    """

    df = event_lifecycle.copy()

    required_columns = [
        "event_id",
        "start_time",
        "end_time",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # Convert timestamps
    df["start_time"] = pd.to_datetime(
        df["start_time"],
        errors="coerce"
    )

    df["end_time"] = pd.to_datetime(
        df["end_time"],
        errors="coerce"
    )

    # Validate timestamps
    if df["start_time"].isna().any():
        raise ValueError(
            "Invalid start_time values found."
        )

    if df["end_time"].isna().any():
        raise ValueError(
            "Invalid end_time values found."
        )

    # Validate event chronology
    invalid_duration = (
        df["end_time"] < df["start_time"]
    )

    if invalid_duration.any():
        raise ValueError(
            "Some events have end_time earlier than start_time."
        )

    # Calculate duration
    df["duration_minutes"] = (
        (
            df["end_time"] - df["start_time"]
        ).dt.total_seconds() / 60
    ).clip(lower=0)

    return df