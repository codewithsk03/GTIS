import pandas as pd


def create_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine FIRMS acquisition date and time
    into a single timestamp column.
    """

    df = df.copy()

    if "acq_date" not in df.columns:
        raise ValueError("Missing required column: acq_date")

    if "acq_time" not in df.columns:
        raise ValueError("Missing required column: acq_time")

    # Convert acquisition time to 4-digit string.
    # Example: 530 -> 0530
    time_value = (
        pd.to_numeric(df["acq_time"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .str.zfill(4)
    )

    # Combine date + time
    df["timestamp"] = pd.to_datetime(
        df["acq_date"].astype("string")
        + " "
        + time_value.str[:2]
        + ":"
        + time_value.str[2:],
        errors="coerce"
    )

    return df