import pandas as pd


def assign_time_windows(
    df: pd.DataFrame,
    window_minutes: int = 30
) -> pd.DataFrame:
    """
    Assign each thermal observation to a fixed temporal window.

    Observations are grouped into time windows so that
    nearby observations can later be combined with spatial
    information to form thermal events.
    """

    df = df.copy()

    required_columns = [
        "timestamp",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    if window_minutes <= 0:
        raise ValueError(
            "window_minutes must be greater than 0."
        )

    if not pd.api.types.is_datetime64_any_dtype(
        df["timestamp"]
    ):
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )

    if df["timestamp"].isna().any():
        raise ValueError(
            "Invalid or missing timestamps found."
        )

    df["time_window"] = (
        df["timestamp"]
        .dt.floor(f"{window_minutes}min")
    )

    return df


def summarize_time_windows(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Summarize observations inside each temporal window.
    """

    if "time_window" not in df.columns:
        raise ValueError(
            "Missing required column: time_window"
        )

    summary = (
        df.groupby("time_window")
        .agg(
            observation_count=(
                "time_window",
                "size"
            ),
            mean_frp=(
                "frp",
                "mean"
            ),
            max_frp=(
                "frp",
                "max"
            )
        )
        .reset_index()
    )

    return summary