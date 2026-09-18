import pandas as pd


def normalize_sensor(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Normalize FIRMS satellite and instrument information
    into a common sensor representation.

    Original satellite and instrument values are preserved.
    """

    df = df.copy()

    required_columns = ["satellite", "instrument"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # --------------------------------------------------
    # Preserve original values
    # --------------------------------------------------

    df["satellite_original"] = df["satellite"]
    df["instrument_original"] = df["instrument"]

    satellite = (
        df["satellite"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    instrument = (
        df["instrument"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    # --------------------------------------------------
    # Normalize sensor family
    # --------------------------------------------------

    df["sensor_family"] = "UNKNOWN"

    modis_mask = (
        instrument.eq("MODIS")
        | satellite.isin(["TERRA", "AQUA"])
    )

    viirs_mask = (
        instrument.eq("VIIRS")
        | satellite.isin(["SNPP", "N20", "N21"])
    )

    df.loc[modis_mask, "sensor_family"] = "MODIS"
    df.loc[viirs_mask, "sensor_family"] = "VIIRS"

    # --------------------------------------------------
    # Normalize satellite name
    # --------------------------------------------------

    df["sensor_name"] = "UNKNOWN"

    df.loc[
        satellite.eq("TERRA"),
        "sensor_name"
    ] = "MODIS_TERRA"

    df.loc[
        satellite.eq("AQUA"),
        "sensor_name"
    ] = "MODIS_AQUA"

    df.loc[
        satellite.eq("SNPP"),
        "sensor_name"
    ] = "VIIRS_SNPP"

    df.loc[
        satellite.eq("N20"),
        "sensor_name"
    ] = "VIIRS_NOAA20"

    df.loc[
        satellite.eq("N21"),
        "sensor_name"
    ] = "VIIRS_NOAA21"

    # --------------------------------------------------
    # Sensor generation
    # --------------------------------------------------

    df["sensor_generation"] = "UNKNOWN"

    df.loc[
        df["sensor_name"].eq("MODIS_TERRA"),
        "sensor_generation"
    ] = "MODIS_C6.1"

    df.loc[
        df["sensor_name"].eq("MODIS_AQUA"),
        "sensor_generation"
    ] = "MODIS_C6.1"

    df.loc[
        df["sensor_name"].isin([
            "VIIRS_SNPP",
            "VIIRS_NOAA20",
            "VIIRS_NOAA21"
        ]),
        "sensor_generation"
    ] = "VIIRS_C2"

    # --------------------------------------------------
    # Sensor quality / source label
    # --------------------------------------------------

    df["sensor_source"] = df["sensor_name"]

    return df