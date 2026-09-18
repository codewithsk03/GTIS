import pandas as pd


def handle_missing_values(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Handle missing values in FIRMS observations.

    Critical fields are not artificially filled.
    Missing values are handled according to field importance.
    """

    df = df.copy()

    # --------------------------------------------------
    # 1. Critical fields
    # --------------------------------------------------
    critical_columns = [
        "latitude",
        "longitude",
        "timestamp"
    ]

    existing_critical = [
        column
        for column in critical_columns
        if column in df.columns
    ]

    if existing_critical:
        df = df.dropna(
            subset=existing_critical
        )

    # --------------------------------------------------
    # 2. FRP
    # --------------------------------------------------
    # FRP is important for thermal intensity.
    # Do NOT fill missing FRP with 0.
    if "frp" in df.columns:
        df["frp_missing"] = df["frp"].isna()

    # --------------------------------------------------
    # 3. Confidence
    # --------------------------------------------------
    # Keep missing confidence as a separate flag.
    if "confidence" in df.columns:
        df["confidence_missing"] = df["confidence"].isna()

    # --------------------------------------------------
    # 4. Brightness temperature
    # --------------------------------------------------
    if "brightness" in df.columns:
        df["brightness_missing"] = df["brightness"].isna()

    if "bright_t31" in df.columns:
        df["bright_t31_missing"] = df["bright_t31"].isna()

    # --------------------------------------------------
    # 5. Reset index
    # --------------------------------------------------
    df = df.reset_index(drop=True)

    return df