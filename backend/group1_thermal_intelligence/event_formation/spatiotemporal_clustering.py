import pandas as pd


def create_spatiotemporal_candidates(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Group thermal observations using both spatial and
    temporal information.

    Each unique spatial_cell + time_window combination
    becomes a spatio-temporal event candidate.

    Note:
    candidate_id is NOT the final thermal event ID.
    Final event linking happens in a later stage.
    """

    df = df.copy()

    required_columns = [
        "spatial_cell",
        "time_window",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # --------------------------------------------------
    # Create candidate IDs
    # --------------------------------------------------

    df["candidate_id"] = (
        df.groupby(
            [
                "spatial_cell",
                "time_window",
            ],
            sort=False
        )
        .ngroup()
    )

    # Add readable prefix
    df["candidate_id"] = (
        "CAND_"
        + df["candidate_id"].astype(str)
    )

    return df


def summarize_spatiotemporal_candidates(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Summarize each spatio-temporal candidate.
    """

    required_columns = [
        "candidate_id",
        "spatial_cell",
        "time_window",
        "latitude",
        "longitude",
        "frp",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    summary = (
        df.groupby(
            [
                "candidate_id",
                "spatial_cell",
                "time_window",
            ],
            sort=False
        )
        .agg(
            observation_count=(
                "candidate_id",
                "size"
            ),
            mean_latitude=(
                "latitude",
                "mean"
            ),
            mean_longitude=(
                "longitude",
                "mean"
            ),
            mean_frp=(
                "frp",
                "mean"
            ),
            max_frp=(
                "frp",
                "max"
            )
        )
        .reset_index()
    )

    return summary