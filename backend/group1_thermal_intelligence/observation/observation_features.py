import pandas as pd
import numpy as np


def build_observation_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Build basic features for each FIRMS thermal observation.
    """

    df = df.copy()

    required_columns = [
        "timestamp",
        "latitude",
        "longitude",
        "frp",
        "brightness",
        "confidence_score",
        "daynight",
        "sensor_family",
        "sensor_name",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # ---------------------------------------------
    # 1. FRP features
    # ---------------------------------------------

    df["frp_log"] = np.log1p(
        df["frp"].clip(lower=0)
    )

    df["frp_missing"] = (
        df["frp"].isna()
    )

    # ---------------------------------------------
    # 2. Brightness features
    # ---------------------------------------------

    df["brightness_missing"] = (
        df["brightness"].isna()
    )

    # ---------------------------------------------
    # 3. Confidence features
    # ---------------------------------------------

    df["confidence_normalized"] = (
        df["confidence_score"] / 100.0
    )

    df["confidence_normalized"] = (
        df["confidence_normalized"].clip(0, 1)
    )

    df["confidence_missing"] = (
        df["confidence_score"].isna()
    )

    # ---------------------------------------------
    # 4. Day / Night features
    # ---------------------------------------------

    daynight = (
        df["daynight"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df["is_daytime"] = (
        daynight == "D"
    ).astype("int8")

    df["is_nighttime"] = (
        daynight == "N"
    ).astype("int8")

    # ---------------------------------------------
    # 5. Temporal features
    # ---------------------------------------------

    df["hour"] = (
        df["timestamp"].dt.hour
    )

    df["day_of_week"] = (
        df["timestamp"].dt.dayofweek
    )

    df["day_of_year"] = (
        df["timestamp"].dt.dayofyear
    )

    df["month"] = (
        df["timestamp"].dt.month
    )

    # ---------------------------------------------
    # 6. Spatial features
    # ---------------------------------------------

    df["latitude_abs"] = (
        df["latitude"].abs()
    )

    df["longitude_abs"] = (
        df["longitude"].abs()
    )

    # ---------------------------------------------
    # 7. Sensor features
    # ---------------------------------------------

    df["is_modis"] = (
        df["sensor_family"] == "MODIS"
    ).astype("int8")

    df["is_viirs"] = (
        df["sensor_family"] == "VIIRS"
    ).astype("int8")

    df["is_viirs_snpp"] = (
        df["sensor_name"] == "VIIRS_SNPP"
    ).astype("int8")

    df["is_viirs_noaa20"] = (
        df["sensor_name"] == "VIIRS_NOAA20"
    ).astype("int8")

    df["is_viirs_noaa21"] = (
        df["sensor_name"] == "VIIRS_NOAA21"
    ).astype("int8")

    return df