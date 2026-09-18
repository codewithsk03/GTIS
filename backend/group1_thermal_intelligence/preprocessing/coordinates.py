import pandas as pd


def validate_and_clean_coordinates(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Validate and clean FIRMS latitude and longitude values.

    Latitude must be between -90 and 90.
    Longitude must be between -180 and 180.
    """

    df = df.copy()

    required_columns = ["latitude", "longitude"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required coordinate column: {column}"
            )

    # Convert coordinates to numeric
    df["latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce"
    )

    # Remove missing coordinates
    df = df.dropna(
        subset=["latitude", "longitude"]
    )

    # Keep only valid geographic coordinates
    valid_coordinates = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    )

    df = df[valid_coordinates]

    # Reset index
    df = df.reset_index(drop=True)

    return df