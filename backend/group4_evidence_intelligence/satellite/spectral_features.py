"""
Spectral feature extraction utilities for THERMO-GUARD.

This module calculates satellite-derived spectral features from
already prepared band values.

It does not:
- download satellite imagery
- search satellite providers
- perform cloud masking
- classify fires
- claim that spectral change proves a fire
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


EPSILON = 1e-10


REQUIRED_IDENTIFIER_COLUMNS = {
    "scene_id",
}


SUPPORTED_FEATURES = {
    "ndvi",
    "ndmi",
    "ndbi",
    "nbr",
    "ndsi",
}


def _safe_normalized_difference(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """
    Calculate a normalized difference:

        (A - B) / (A + B)

    Small denominators are protected against division instability.
    """

    numerator = pd.to_numeric(
        numerator,
        errors="coerce",
    )

    denominator = pd.to_numeric(
        denominator,
        errors="coerce",
    )

    result = (
        numerator - denominator
    ) / (
        numerator + denominator
    ).where(
        lambda x: x.abs() > EPSILON,
        np.nan,
    )

    return result.clip(
        lower=-1.0,
        upper=1.0,
    )


def validate_band_values(
    bands: pd.DataFrame,
    required_bands: Iterable[str],
) -> None:
    """
    Validate a dataframe containing satellite band values.

    Band values are expected to be non-negative reflectance-like
    measurements. The function does not assume a particular scaling
    factor because providers may supply different numeric scales.
    """

    if not isinstance(
        bands,
        pd.DataFrame,
    ):
        raise TypeError(
            "bands must be a pandas DataFrame."
        )

    missing_identifiers = (
        REQUIRED_IDENTIFIER_COLUMNS
        - set(bands.columns)
    )

    if missing_identifiers:
        raise ValueError(
            "Missing required identifier columns: "
            f"{sorted(missing_identifiers)}"
        )

    required_bands = set(required_bands)

    missing_bands = (
        required_bands - set(bands.columns)
    )

    if missing_bands:
        raise ValueError(
            "Missing required bands: "
            f"{sorted(missing_bands)}"
        )

    if bands.empty:
        raise ValueError(
            "Band dataframe is empty."
        )

    for band in required_bands:
        values = pd.to_numeric(
            bands[band],
            errors="coerce",
        )

        if values.isna().any():
            raise ValueError(
                f"Band '{band}' contains invalid values."
            )

        if np.isinf(values).any():
            raise ValueError(
                f"Band '{band}' contains infinite values."
            )

        if (values < 0).any():
            raise ValueError(
                f"Band '{band}' contains negative values."
            )


def calculate_ndvi(
    red: pd.Series,
    nir: pd.Series,
) -> pd.Series:
    """
    Normalized Difference Vegetation Index.

        NDVI = (NIR - Red) / (NIR + Red)
    """

    return _safe_normalized_difference(
        nir,
        red,
    )


def calculate_ndmi(
    nir: pd.Series,
    swir1: pd.Series,
) -> pd.Series:
    """
    Normalized Difference Moisture Index.

        NDMI = (NIR - SWIR1) / (NIR + SWIR1)
    """

    return _safe_normalized_difference(
        nir,
        swir1,
    )


def calculate_ndbi(
    swir1: pd.Series,
    nir: pd.Series,
) -> pd.Series:
    """
    Normalized Difference Built-up Index.

        NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)
    """

    return _safe_normalized_difference(
        swir1,
        nir,
    )


def calculate_nbr(
    nir: pd.Series,
    swir2: pd.Series,
) -> pd.Series:
    """
    Normalized Burn Ratio.

        NBR = (NIR - SWIR2) / (NIR + SWIR2)

    NBR is useful for assessing vegetation/burn-related surface
    differences, but it is not by itself a fire detector.
    """

    return _safe_normalized_difference(
        nir,
        swir2,
    )


def calculate_ndsi(
    green: pd.Series,
    swir1: pd.Series,
) -> pd.Series:
    """
    Normalized Difference Snow Index.

        NDSI = (Green - SWIR1) / (Green + SWIR1)
    """

    return _safe_normalized_difference(
        green,
        swir1,
    )


def build_spectral_features(
    bands: pd.DataFrame,
    *,
    features: Iterable[str] | None = None,
) -> pd.DataFrame:
    """
    Calculate requested spectral features.

    Expected canonical band names:

        blue
        green
        red
        nir
        swir1
        swir2

    Parameters
    ----------
    bands:
        Dataframe containing scene_id and required band values.

    features:
        Requested feature names.

    Returns
    -------
    pandas.DataFrame
        Scene-level spectral feature dataframe.
    """

    if features is None:
        features = [
            "ndvi",
            "ndmi",
            "ndbi",
            "nbr",
            "ndsi",
        ]

    features = list(features)

    unsupported = (
        set(features) - SUPPORTED_FEATURES
    )

    if unsupported:
        raise ValueError(
            "Unsupported spectral features: "
            f"{sorted(unsupported)}"
        )

    required_bands = set()

    if "ndvi" in features:
        required_bands.update(
            ["red", "nir"]
        )

    if "ndmi" in features:
        required_bands.update(
            ["nir", "swir1"]
        )

    if "ndbi" in features:
        required_bands.update(
            ["swir1", "nir"]
        )

    if "nbr" in features:
        required_bands.update(
            ["nir", "swir2"]
        )

    if "ndsi" in features:
        required_bands.update(
            ["green", "swir1"]
        )

    validate_band_values(
        bands,
        required_bands,
    )

    output = bands[
        ["scene_id"]
    ].copy()

    if "source_id" in bands.columns:
        output["source_id"] = bands[
            "source_id"
        ].values

    if "acquisition_time" in bands.columns:
        output["acquisition_time"] = pd.to_datetime(
            bands["acquisition_time"],
            errors="coerce",
        ).values

    if "ndvi" in features:
        output["ndvi"] = calculate_ndvi(
            bands["red"],
            bands["nir"],
        )

    if "ndmi" in features:
        output["ndmi"] = calculate_ndmi(
            bands["nir"],
            bands["swir1"],
        )

    if "ndbi" in features:
        output["ndbi"] = calculate_ndbi(
            bands["swir1"],
            bands["nir"],
        )

    if "nbr" in features:
        output["nbr"] = calculate_nbr(
            bands["nir"],
            bands["swir2"],
        )

    if "ndsi" in features:
        output["ndsi"] = calculate_ndsi(
            bands["green"],
            bands["swir1"],
        )

    return output.reset_index(
        drop=True
    )


def calculate_spectral_change(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    feature_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """
    Calculate after-minus-before spectral change.

    The two dataframes must contain matching scene/event keys
    represented by the same row order.

    A negative change in NBR/NDVI, for example, may provide contextual
    evidence of surface/vegetation change but should not be interpreted
    as proof of an industrial fire.
    """

    if not isinstance(
        before,
        pd.DataFrame,
    ):
        raise TypeError(
            "before must be a pandas DataFrame."
        )

    if not isinstance(
        after,
        pd.DataFrame,
    ):
        raise TypeError(
            "after must be a pandas DataFrame."
        )

    if len(before) != len(after):
        raise ValueError(
            "before and after must contain "
            "the same number of rows."
        )

    if feature_columns is None:
        feature_columns = [
            column
            for column in SUPPORTED_FEATURES
            if column in before.columns
            and column in after.columns
        ]

    feature_columns = list(
        feature_columns
    )

    if not feature_columns:
        raise ValueError(
            "No common spectral feature columns found."
        )

    missing_before = (
        set(feature_columns)
        - set(before.columns)
    )

    missing_after = (
        set(feature_columns)
        - set(after.columns)
    )

    if missing_before:
        raise ValueError(
            "Missing features in before dataframe: "
            f"{sorted(missing_before)}"
        )

    if missing_after:
        raise ValueError(
            "Missing features in after dataframe: "
            f"{sorted(missing_after)}"
        )

    if "scene_id" not in before.columns:
        raise ValueError(
            "before must contain scene_id."
        )

    if "scene_id" not in after.columns:
        raise ValueError(
            "after must contain scene_id."
        )

    output = pd.DataFrame()

    output["before_scene_id"] = (
        before["scene_id"].values
    )

    output["after_scene_id"] = (
        after["scene_id"].values
    )

    for feature in feature_columns:
        before_values = pd.to_numeric(
            before[feature],
            errors="coerce",
        )

        after_values = pd.to_numeric(
            after[feature],
            errors="coerce",
        )

        output[
            f"{feature}_change"
        ] = (
            after_values.values
            - before_values.values
        )

    return output.reset_index(
        drop=True
    )


def summarize_spectral_features(
    features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate simple summary statistics for spectral features.
    """

    if not isinstance(
        features,
        pd.DataFrame,
    ):
        raise TypeError(
            "features must be a pandas DataFrame."
        )

    feature_columns = [
        column
        for column in SUPPORTED_FEATURES
        if column in features.columns
    ]

    if not feature_columns:
        raise ValueError(
            "No supported spectral feature "
            "columns found."
        )

    summary = []

    for feature in feature_columns:
        values = pd.to_numeric(
            features[feature],
            errors="coerce",
        ).dropna()

        if values.empty:
            continue

        summary.append(
            {
                "feature": feature,
                "count": int(values.size),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "min": float(values.min()),
                "max": float(values.max()),
                "std": float(values.std()),
            }
        )

    return pd.DataFrame(
        summary
    )


def validate_spectral_output(
    output: pd.DataFrame,
) -> None:
    """
    Validate spectral feature output.
    """

    if not isinstance(
        output,
        pd.DataFrame,
    ):
        raise TypeError(
            "output must be a pandas DataFrame."
        )

    if output.empty:
        raise ValueError(
            "Spectral feature output is empty."
        )

    if "scene_id" not in output.columns:
        raise ValueError(
            "scene_id missing from output."
        )

    feature_columns = [
        column
        for column in SUPPORTED_FEATURES
        if column in output.columns
    ]

    if not feature_columns:
        raise ValueError(
            "No spectral features found in output."
        )

    for feature in feature_columns:
        values = pd.to_numeric(
            output[feature],
            errors="coerce",
        )

        if values.isna().any():
            raise ValueError(
                f"{feature} contains invalid values."
            )

        if ((values < -1) | (values > 1)).any():
            raise ValueError(
                f"{feature} contains values "
                "outside [-1, 1]."
            )

    print(
        "Spectral feature validation: PASS"
    )