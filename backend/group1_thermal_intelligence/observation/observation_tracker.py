import pandas as pd


def create_observation_ids(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Create a unique ID for every FIRMS observation.
    """

    df = df.copy()

    required_columns = [
        "timestamp",
        "latitude",
        "longitude",
        "satellite",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    df["observation_id"] = (
        "OBS_" + df.index.astype(str)
    )

    return df