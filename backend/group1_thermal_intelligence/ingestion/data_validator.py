import pandas as pd


REQUIRED_COLUMNS = [
    "latitude",
    "longitude",
    "brightness",
    "scan",
    "track",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
    "confidence",
    "version",
    "bright_t31",
    "frp",
    "daynight",
    "type",
]


def validate_columns(df: pd.DataFrame) -> None:
    """
    Check whether all required FIRMS columns are present.
    """

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


def validate_coordinates(df: pd.DataFrame) -> None:
    """
    Validate latitude and longitude ranges.
    """

    invalid_latitude = ~df["latitude"].between(-90, 90)
    invalid_longitude = ~df["longitude"].between(-180, 180)

    if invalid_latitude.any():
        raise ValueError(
            f"Invalid latitude values found: "
            f"{invalid_latitude.sum()}"
        )

    if invalid_longitude.any():
        raise ValueError(
            f"Invalid longitude values found: "
            f"{invalid_longitude.sum()}"
        )


def validate_frp(df: pd.DataFrame) -> None:
    """
    Validate FRP values.
    """

    frp = pd.to_numeric(
        df["frp"],
        errors="coerce"
    )

    invalid_frp = frp.isna() | (frp < 0)

    if invalid_frp.any():
        raise ValueError(
            f"Invalid FRP values found: "
            f"{invalid_frp.sum()}"
        )


def validate_dates(df: pd.DataFrame) -> None:
    """
    Validate acquisition dates.
    """

    dates = pd.to_datetime(
        df["acq_date"],
        errors="coerce"
    )

    invalid_dates = dates.isna()

    if invalid_dates.any():
        raise ValueError(
            f"Invalid acquisition dates found: "
            f"{invalid_dates.sum()}"
        )


def validate_daynight(df: pd.DataFrame) -> None:
    """
    Validate day/night values.
    """

    valid_values = {"D", "N"}

    values = (
        df["daynight"]
        .astype(str)
        .str.upper()
    )

    invalid = ~values.isin(valid_values)

    if invalid.any():
        raise ValueError(
            f"Invalid day/night values found: "
            f"{invalid.sum()}"
        )


def validate_firms_data(df: pd.DataFrame) -> bool:
    """
    Run all FIRMS validation checks.
    """

    if df.empty:
        raise ValueError("FIRMS dataset is empty.")

    validate_columns(df)
    validate_coordinates(df)
    validate_frp(df)
    validate_dates(df)
    validate_daynight(df)

    return True