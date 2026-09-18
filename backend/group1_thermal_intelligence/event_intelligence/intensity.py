import pandas as pd
import numpy as np


def calculate_event_intensity(
    event_lifecycle: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate thermal intensity metrics for each thermal event.

    Parameters
    ----------
    event_lifecycle : pd.DataFrame
        Event-level dataframe containing FRP statistics.

    Returns
    -------
    pd.DataFrame
        Event dataframe with thermal intensity metrics.
    """

    df = event_lifecycle.copy()

    required_columns = [
        "event_id",
        "mean_frp",
        "max_frp",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # Convert FRP values to numeric
    df["mean_frp"] = pd.to_numeric(
        df["mean_frp"],
        errors="coerce"
    )

    df["max_frp"] = pd.to_numeric(
        df["max_frp"],
        errors="coerce"
    )

    # Validate FRP
    if df["mean_frp"].isna().any():
        raise ValueError(
            "Invalid mean_frp values found."
        )

    if df["max_frp"].isna().any():
        raise ValueError(
            "Invalid max_frp values found."
        )

    if (df["mean_frp"] < 0).any():
        raise ValueError(
            "Negative mean_frp values found."
        )

    if (df["max_frp"] < 0).any():
        raise ValueError(
            "Negative max_frp values found."
        )

    # Intensity range
    df["frp_range"] = (
        df["max_frp"] - df["mean_frp"]
    ).clip(lower=0)

    # Approximate event intensity variation
    df["frp_variation_ratio"] = np.where(
        df["mean_frp"] > 0,
        df["frp_range"] / df["mean_frp"],
        0.0
    )

    # Log transformed FRP
    df["mean_frp_log"] = np.log1p(
        df["mean_frp"]
    )

    df["max_frp_log"] = np.log1p(
        df["max_frp"]
    )

    # Relative intensity ratio
    df["max_to_mean_frp_ratio"] = np.where(
        df["mean_frp"] > 0,
        df["max_frp"] / df["mean_frp"],
        0.0
    )

    # Basic intensity category
    def classify_intensity(frp):
        if frp < 10:
            return "low"
        elif frp < 50:
            return "moderate"
        elif frp < 100:
            return "high"
        else:
            return "very_high"

    df["intensity_category"] = (
        df["max_frp"].apply(classify_intensity)
    )

    return df