import pandas as pd


def clean_firms_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic cleaning on NASA FIRMS observations.

    The original DataFrame is not modified.
    """

    df = df.copy()

    # --------------------------------------------------
    # 1. Remove completely empty rows
    # --------------------------------------------------
    df = df.dropna(how="all")

    # --------------------------------------------------
    # 2. Remove exact duplicate rows
    # --------------------------------------------------
    df = df.drop_duplicates()

    # --------------------------------------------------
    # 3. Clean column names
    # --------------------------------------------------
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
    )

    # --------------------------------------------------
    # 4. Convert numeric columns
    # --------------------------------------------------
    numeric_columns = [
        "latitude",
        "longitude",
        "brightness",
        "scan",
        "track",
        "bright_t31",
        "frp"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # --------------------------------------------------
    # 5. Clean categorical/text columns
    # --------------------------------------------------
    text_columns = [
        "satellite",
        "instrument",
        "confidence",
        "version",
        "daynight",
        "type"
    ]

    for column in text_columns:
        if column in df.columns:
            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
            )

    # --------------------------------------------------
    # 6. Remove invalid coordinates
    # --------------------------------------------------
    if "latitude" in df.columns and "longitude" in df.columns:

        valid_coordinates = (
            df["latitude"].between(-90, 90)
            & df["longitude"].between(-180, 180)
        )

        df = df[valid_coordinates]

    # --------------------------------------------------
    # 7. Remove invalid FRP
    # --------------------------------------------------
    if "frp" in df.columns:

        df = df[
            df["frp"].notna()
            & (df["frp"] >= 0)
        ]

    # --------------------------------------------------
    # 8. Reset index
    # --------------------------------------------------
    df = df.reset_index(drop=True)

    return df