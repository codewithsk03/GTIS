import pandas as pd


def normalize_confidence(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Convert FIRMS confidence values into a common
    confidence score between 0 and 100.

    Original confidence value is preserved.
    """

    df = df.copy()

    if "confidence" not in df.columns:
        raise ValueError(
            "Missing required column: confidence"
        )

    # Preserve original confidence
    df["confidence_original"] = df["confidence"]

    # --------------------------------------------------
    # Convert confidence to string for categorical values
    # --------------------------------------------------
    confidence_text = (
        df["confidence"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    # --------------------------------------------------
    # Numeric confidence
    # --------------------------------------------------
    numeric_confidence = pd.to_numeric(
        confidence_text,
        errors="coerce"
    )

    # --------------------------------------------------
    # VIIRS categorical confidence
    # L = Low
    # N = Nominal
    # H = High
    # --------------------------------------------------
    categorical_confidence = confidence_text.map({
        "L": 30.0,
        "N": 60.0,
        "H": 90.0
    })

    # --------------------------------------------------
    # Use numeric where available,
    # categorical mapping otherwise
    # --------------------------------------------------
    df["confidence_score"] = (
        numeric_confidence
        .fillna(categorical_confidence)
    )

    # --------------------------------------------------
    # Flag missing confidence
    # --------------------------------------------------
    df["confidence_missing"] = (
        df["confidence_score"].isna()
    )

    return df