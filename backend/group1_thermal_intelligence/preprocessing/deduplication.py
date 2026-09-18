import pandas as pd


def remove_duplicate_observations(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Remove duplicate FIRMS observations.

    The original DataFrame is not modified.
    """

    df = df.copy()

    # Columns that identify an observation
    observation_columns = [
        "latitude",
        "longitude",
        "acq_date",
        "acq_time",
        "satellite",
        "instrument",
    ]

    # Use only columns that actually exist
    available_columns = [
        column
        for column in observation_columns
        if column in df.columns
    ]

    if not available_columns:
        raise ValueError(
            "No valid observation columns found "
            "for deduplication."
        )

    before_count = len(df)

    df = df.drop_duplicates(
        subset=available_columns,
        keep="first"
    )

    df = df.reset_index(drop=True)

    after_count = len(df)

    print("Duplicate observations removed:",
          before_count - after_count)

    return df