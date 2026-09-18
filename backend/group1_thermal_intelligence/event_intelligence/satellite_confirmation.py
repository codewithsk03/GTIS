import pandas as pd


def calculate_satellite_confirmation(
    candidates: pd.DataFrame,
    candidate_events: pd.DataFrame,
) -> pd.DataFrame:

    required_candidates = [
        "candidate_id",
        "satellite",
        "instrument",
    ]

    required_events = [
        "candidate_id",
        "event_id",
    ]

    missing_candidates = [
        c for c in required_candidates
        if c not in candidates.columns
    ]

    missing_events = [
        c for c in required_events
        if c not in candidate_events.columns
    ]

    if missing_candidates:
        raise ValueError(
            f"Missing candidate columns: {missing_candidates}"
        )

    if missing_events:
        raise ValueError(
            f"Missing event columns: {missing_events}"
        )

    # Keep only required columns
    df = candidates[
        ["candidate_id", "satellite", "instrument"]
    ].copy()

    # Normalize strings
    df["satellite"] = (
        df["satellite"]
        .astype("string")
        .str.upper()
        .str.strip()
    )

    df["instrument"] = (
        df["instrument"]
        .astype("string")
        .str.upper()
        .str.strip()
    )

    # --------------------------------------------------
    # 1. Candidate-level satellite aggregation
    # --------------------------------------------------

    confirmation = (
        df.groupby("candidate_id", sort=False)
        .agg(
            satellite_count=("satellite", "nunique"),
            instrument_count=("instrument", "nunique"),
            candidate_observation_count=("satellite", "size"),
        )
        .reset_index()
    )

    # --------------------------------------------------
    # 2. Satellite flags
    # --------------------------------------------------

    satellite_flags = (
        df.assign(
            is_modis=df["satellite"].str.contains(
                "MODIS", na=False
            ),
            is_snpp=df["satellite"].str.contains(
                "SNPP", na=False
            ),
            is_noaa20=df["satellite"].str.contains(
                "NOAA-20|NOAA20", na=False
            ),
            is_noaa21=df["satellite"].str.contains(
                "NOAA-21|NOAA21", na=False
            ),
        )
        .groupby("candidate_id", sort=False)
        .agg(
            has_modis=("is_modis", "max"),
            has_snpp=("is_snpp", "max"),
            has_noaa20=("is_noaa20", "max"),
            has_noaa21=("is_noaa21", "max"),
        )
        .reset_index()
    )

    confirmation = confirmation.merge(
        satellite_flags,
        on="candidate_id",
        how="left",
    )

    # --------------------------------------------------
    # 3. Confirmation level
    # --------------------------------------------------

    confirmation["multi_satellite_confirmation"] = (
        confirmation["satellite_count"] >= 2
    )

    confirmation["confirmation_level"] = pd.cut(
        confirmation["satellite_count"],
        bins=[0, 1, 2, 3, float("inf")],
        labels=["single", "dual", "triple", "multi"],
    ).astype("string")

    # --------------------------------------------------
    # 4. Candidate -> Event mapping
    # --------------------------------------------------

    event_mapping = candidate_events[
        ["candidate_id", "event_id"]
    ].drop_duplicates()

    result = event_mapping.merge(
        confirmation,
        on="candidate_id",
        how="left",
        sort=False,
    )

    return result