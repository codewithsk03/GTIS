import pandas as pd
import h3


def assign_spatial_cells(
    df: pd.DataFrame,
    resolution: int = 8,
    chunk_size: int = 500_000
) -> pd.DataFrame:
    """
    Assign every thermal observation to an H3 spatial cell.

    Processing is done in chunks to avoid excessive memory usage
    on large FIRMS datasets.
    """

    df = df.copy()

    required_columns = [
        "latitude",
        "longitude",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    if not 0 <= resolution <= 15:
        raise ValueError(
            "H3 resolution must be between 0 and 15."
        )

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than 0."
        )

    spatial_cells = []

    total_rows = len(df)

    for start in range(0, total_rows, chunk_size):

        end = min(
            start + chunk_size,
            total_rows
        )

        chunk = df.iloc[start:end]

        cells = [
            h3.latlng_to_cell(
                float(latitude),
                float(longitude),
                int(resolution)
            )
            for latitude, longitude
            in zip(
                chunk["latitude"],
                chunk["longitude"]
            )
        ]

        spatial_cells.extend(cells)

        print(
            f"Processed spatial rows: "
            f"{end:,}/{total_rows:,}"
        )

    df["spatial_cell"] = spatial_cells

    return df


def summarize_spatial_cells(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Summarize thermal observations by H3 spatial cell.
    """

    if "spatial_cell" not in df.columns:
        raise ValueError(
            "Missing required column: spatial_cell"
        )

    summary = (
        df.groupby("spatial_cell")
        .agg(
            observation_count=(
                "spatial_cell",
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