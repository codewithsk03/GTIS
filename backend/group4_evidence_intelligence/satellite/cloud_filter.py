"""
Cloud filtering utilities for THERMO-GUARD satellite evidence.

This module evaluates satellite scene usability based on cloud cover.
It does not download imagery or perform spectral analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


REQUIRED_COLUMNS = {
    "scene_id",
    "source_id",
    "acquisition_time",
    "cloud_cover",
}


OUTPUT_COLUMNS = [
    "scene_id",
    "source_id",
    "acquisition_time",
    "cloud_cover",
    "cloud_category",
    "is_usable",
    "usability_score",
]


@dataclass(frozen=True)
class CloudThresholds:
    """
    Cloud-cover thresholds used for scene classification.

    clear:
        0 <= cloud < clear_max

    partial:
        clear_max <= cloud < partial_max

    cloudy:
        partial_max <= cloud <= 100
    """

    clear_max: float = 20.0
    partial_max: float = 60.0


DEFAULT_THRESHOLDS = CloudThresholds()


def validate_cloud_input(
    scenes: pd.DataFrame,
) -> None:
    """
    Validate satellite scene metadata for cloud filtering.
    """

    if not isinstance(scenes, pd.DataFrame):
        raise TypeError(
            "scenes must be a pandas DataFrame."
        )

    missing = REQUIRED_COLUMNS - set(scenes.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if scenes.empty:
        raise ValueError(
            "Scene dataframe is empty."
        )

    if scenes["scene_id"].isna().any():
        raise ValueError(
            "scene_id contains missing values."
        )

    if scenes["source_id"].isna().any():
        raise ValueError(
            "source_id contains missing values."
        )

    acquisition_time = pd.to_datetime(
        scenes["acquisition_time"],
        errors="coerce",
    )

    if acquisition_time.isna().any():
        raise ValueError(
            "acquisition_time contains invalid timestamps."
        )

    cloud_cover = pd.to_numeric(
        scenes["cloud_cover"],
        errors="coerce",
    )

    if cloud_cover.isna().any():
        raise ValueError(
            "cloud_cover contains invalid values."
        )

    if ((cloud_cover < 0) | (cloud_cover > 100)).any():
        raise ValueError(
            "cloud_cover must be between 0 and 100."
        )


def validate_thresholds(
    thresholds: CloudThresholds,
) -> None:
    """
    Validate cloud threshold configuration.
    """

    if not isinstance(
        thresholds,
        CloudThresholds,
    ):
        raise TypeError(
            "thresholds must be CloudThresholds."
        )

    if not (
        0 < thresholds.clear_max < 100
    ):
        raise ValueError(
            "clear_max must be between 0 and 100."
        )

    if not (
        thresholds.clear_max
        < thresholds.partial_max
        <= 100
    ):
        raise ValueError(
            "partial_max must be greater than "
            "clear_max and <= 100."
        )


def classify_cloud_cover(
    cloud_cover: pd.Series,
    thresholds: CloudThresholds = DEFAULT_THRESHOLDS,
) -> pd.Series:
    """
    Classify scenes into clear, partial, or cloudy.
    """

    validate_thresholds(thresholds)

    values = pd.to_numeric(
        cloud_cover,
        errors="coerce",
    )

    result = pd.Series(
        "cloudy",
        index=values.index,
        dtype="object",
    )

    result.loc[
        values < thresholds.clear_max
    ] = "clear"

    result.loc[
        (
            values >= thresholds.clear_max
        )
        & (
            values < thresholds.partial_max
        )
    ] = "partial"

    result.loc[
        values.isna()
    ] = "invalid"

    return result


def calculate_usability_score(
    cloud_cover: pd.Series,
) -> pd.Series:
    """
    Convert cloud cover into a 0-1 usability score.

    0% cloud  -> 1.0
    100% cloud -> 0.0
    """

    values = pd.to_numeric(
        cloud_cover,
        errors="coerce",
    )

    score = 1.0 - (
        values / 100.0
    )

    return score.clip(
        lower=0.0,
        upper=1.0,
    )


def filter_cloudy_scenes(
    scenes: pd.DataFrame,
    *,
    max_cloud_cover: float = 60.0,
) -> pd.DataFrame:
    """
    Keep scenes whose cloud cover is within the
    configured maximum.
    """

    validate_cloud_input(scenes)

    if not 0 <= max_cloud_cover <= 100:
        raise ValueError(
            "max_cloud_cover must be between 0 and 100."
        )

    output = scenes.copy()

    output["cloud_cover"] = pd.to_numeric(
        output["cloud_cover"],
        errors="coerce",
    )

    output = output[
        output["cloud_cover"] <= max_cloud_cover
    ].copy()

    return output.reset_index(drop=True)


def build_cloud_filter(
    scenes: pd.DataFrame,
    *,
    thresholds: CloudThresholds = DEFAULT_THRESHOLDS,
    max_usable_cloud: float = 60.0,
) -> pd.DataFrame:
    """
    Build standardized cloud-quality information
    for satellite scenes.
    """

    validate_cloud_input(scenes)
    validate_thresholds(thresholds)

    if not 0 <= max_usable_cloud <= 100:
        raise ValueError(
            "max_usable_cloud must be between 0 and 100."
        )

    output = scenes.copy()

    output["acquisition_time"] = pd.to_datetime(
        output["acquisition_time"],
        errors="coerce",
    )

    output["cloud_cover"] = pd.to_numeric(
        output["cloud_cover"],
        errors="coerce",
    )

    output["cloud_category"] = (
        classify_cloud_cover(
            output["cloud_cover"],
            thresholds=thresholds,
        )
    )

    output["is_usable"] = (
        output["cloud_cover"]
        <= max_usable_cloud
    )

    output["usability_score"] = (
        calculate_usability_score(
            output["cloud_cover"]
        )
    )

    output = output[
        OUTPUT_COLUMNS
    ].sort_values(
        [
            "is_usable",
            "usability_score",
        ],
        ascending=[
            False,
            False,
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    return output


def select_best_scene(
    cloud_results: pd.DataFrame,
) -> pd.Series | None:
    """
    Select the most usable scene.

    Priority:
    1. Usable scenes
    2. Lowest cloud cover
    3. Highest usability score
    """

    if not isinstance(
        cloud_results,
        pd.DataFrame,
    ):
        raise TypeError(
            "cloud_results must be a pandas DataFrame."
        )

    if cloud_results.empty:
        return None

    usable = cloud_results[
        cloud_results["is_usable"]
    ].copy()

    if usable.empty:
        return None

    usable = usable.sort_values(
        [
            "cloud_cover",
            "usability_score",
        ],
        ascending=[
            True,
            False,
        ],
        kind="mergesort",
    )

    return usable.iloc[0]


def validate_cloud_output(
    output: pd.DataFrame,
) -> None:
    """
    Validate cloud filtering output.
    """

    if not isinstance(
        output,
        pd.DataFrame,
    ):
        raise TypeError(
            "output must be a pandas DataFrame."
        )

    missing = set(
        OUTPUT_COLUMNS
    ) - set(output.columns)

    if missing:
        raise ValueError(
            f"Missing output columns: {sorted(missing)}"
        )

    if output.empty:
        print(
            "Cloud filter validation: "
            "PASS (empty output)"
        )
        return

    valid_categories = {
        "clear",
        "partial",
        "cloudy",
        "invalid",
    }

    categories = set(
        output["cloud_category"]
        .dropna()
        .unique()
    )

    invalid_categories = (
        categories - valid_categories
    )

    if invalid_categories:
        raise ValueError(
            f"Invalid cloud categories: "
            f"{invalid_categories}"
        )

    cloud = pd.to_numeric(
        output["cloud_cover"],
        errors="coerce",
    )

    if cloud.isna().any():
        raise ValueError(
            "cloud_cover contains invalid values."
        )

    if ((cloud < 0) | (cloud > 100)).any():
        raise ValueError(
            "cloud_cover outside 0-100 range."
        )

    scores = pd.to_numeric(
        output["usability_score"],
        errors="coerce",
    )

    if scores.isna().any():
        raise ValueError(
            "usability_score contains invalid values."
        )

    if ((scores < 0) | (scores > 1)).any():
        raise ValueError(
            "usability_score outside 0-1 range."
        )

    if output["is_usable"].isna().any():
        raise ValueError(
            "is_usable contains missing values."
        )

    print(
        "Cloud filter validation: PASS"
    )