from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ============================================================
# REQUIRED INPUT COLUMNS
# ============================================================

REQUIRED_MATCH_COLUMNS = [
    "event_id",
    "flare_match_found",
    "matched_flare_id",
    "nearest_flare_distance_km",
    "flare_match_strength",
]

REQUIRED_FLARE_COLUMNS = [
    "flare_id",
    "latitude",
    "longitude",
    "country",
    "first_year",
    "last_year",
    "field_type",
    "field_name",
    "field_operator",
    "location_type",
    "flare_level",
]


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_COLUMNS = [
    "event_id",
    "flare_match_found",
    "matched_flare_id",
    "nearest_flare_distance_km",
    "flare_match_strength",
    "flare_country",
    "flare_first_year",
    "flare_last_year",
    "flare_field_type",
    "flare_field_name",
    "flare_field_operator",
    "flare_location_type",
    "flare_level",
    "flare_distance_score",
    "flare_type_score",
    "flare_level_score",
    "flare_evidence_score",
    "flare_evidence_category",
]


# ============================================================
# VALIDATION
# ============================================================

def validate_flare_evidence_input(
    matches: pd.DataFrame,
    flare_sources: pd.DataFrame,
) -> None:
    """Validate inputs required for flare evidence enrichment."""

    if not isinstance(matches, pd.DataFrame):
        raise TypeError("matches must be a pandas DataFrame.")

    if not isinstance(flare_sources, pd.DataFrame):
        raise TypeError(
            "flare_sources must be a pandas DataFrame."
        )

    missing_matches = [
        col
        for col in REQUIRED_MATCH_COLUMNS
        if col not in matches.columns
    ]

    if missing_matches:
        raise ValueError(
            f"Missing match columns: {missing_matches}"
        )

    missing_flares = [
        col
        for col in REQUIRED_FLARE_COLUMNS
        if col not in flare_sources.columns
    ]

    if missing_flares:
        raise ValueError(
            f"Missing flare-source columns: {missing_flares}"
        )

    if matches["event_id"].duplicated().any():
        raise ValueError(
            "matches must contain unique event_id values."
        )

    if flare_sources["flare_id"].duplicated().any():
        raise ValueError(
            "flare_sources must contain unique flare_id values."
        )


def validate_flare_evidence_output(
    df: pd.DataFrame,
) -> bool:
    """Validate final flare evidence output."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Output must be a pandas DataFrame.")

    missing = [
        col
        for col in OUTPUT_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing output columns: {missing}"
        )

    if df["event_id"].duplicated().any():
        raise ValueError(
            "event_id must be unique."
        )

    if not df["flare_match_found"].isin(
        [True, False]
    ).all():
        raise ValueError(
            "flare_match_found must contain only True/False."
        )

    distance = pd.to_numeric(
        df["nearest_flare_distance_km"],
        errors="coerce",
    )

    valid_distance = distance.dropna()

    if (valid_distance < 0).any():
        raise ValueError(
            "nearest_flare_distance_km cannot be negative."
        )

    score_columns = [
        "flare_distance_score",
        "flare_type_score",
        "flare_level_score",
        "flare_evidence_score",
    ]

    for column in score_columns:
        values = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        valid = values.dropna()

        if len(valid) > 0:
            if not np.isfinite(
                valid.to_numpy(dtype=float)
            ).all():
                raise ValueError(
                    f"{column} contains non-finite values."
                )

            if not (
                (valid >= 0)
                & (valid <= 1)
            ).all():
                raise ValueError(
                    f"{column} must be between 0 and 1."
                )

    return True


# ============================================================
# SCORE HELPERS
# ============================================================

def _distance_score(
    distance_km: float,
    max_distance_km: float = 5.0,
) -> float:
    """
    Convert distance to a normalized proximity score.

    0 km -> 1.0
    max_distance_km -> 0.0
    """

    if not np.isfinite(distance_km):
        return 0.0

    if max_distance_km <= 0:
        raise ValueError(
            "max_distance_km must be > 0."
        )

    score = 1.0 - (
        float(distance_km)
        / float(max_distance_km)
    )

    return float(
        np.clip(score, 0.0, 1.0)
    )


def _field_type_score(
    field_type: Optional[str],
) -> float:
    """
    Score source-type metadata.

    OIL/GAS are treated as direct petroleum-related
    flare-source context.

    Missing/unknown metadata receives a neutral
    low-information score.
    """

    if field_type is None:
        return 0.0

    value = str(field_type).strip().upper()

    if value == "GAS":
        return 1.0

    if value == "OIL":
        return 0.90

    if value in {"OIL/GAS", "GAS/OIL"}:
        return 0.95

    return 0.50


def _flare_level_score(
    flare_level: Optional[str],
) -> float:
    """
    Normalize World Bank flare-level metadata.
    """

    if flare_level is None:
        return 0.0

    value = str(flare_level).strip().upper()

    mapping = {
        "SMALL": 0.50,
        "MEDIUM": 0.75,
        "LARGE": 1.00,
    }

    return float(
        mapping.get(value, 0.50)
    )


def _match_strength_score(
    strength: Optional[str],
) -> float:
    """
    Convert existing Group 1 match strength into
    normalized supporting evidence.
    """

    if strength is None:
        return 0.0

    value = str(strength).strip().lower()

    mapping = {
        "strong": 1.00,
        "moderate": 0.75,
        "weak": 0.50,
    }

    return float(
        mapping.get(value, 0.0)
    )


# ============================================================
# EVIDENCE SCORE
# ============================================================

def calculate_flare_evidence_score(
    distance_km: float,
    match_strength: Optional[str],
    field_type: Optional[str],
    flare_level: Optional[str],
    max_distance_km: float = 5.0,
) -> float:
    """
    Calculate supporting flare evidence.

    Components:
        distance       35%
        match strength 30%
        field type     20%
        flare level    15%

    This is an evidence score, NOT a probability and
    NOT proof that the event is a gas flare.
    """

    distance_component = _distance_score(
        distance_km,
        max_distance_km=max_distance_km,
    )

    strength_component = _match_strength_score(
        match_strength
    )

    type_component = _field_type_score(
        field_type
    )

    level_component = _flare_level_score(
        flare_level
    )

    score = (
        0.35 * distance_component
        + 0.30 * strength_component
        + 0.20 * type_component
        + 0.15 * level_component
    )

    return float(
        np.clip(score, 0.0, 1.0)
    )


def categorize_flare_evidence(
    score: float,
    matched: bool,
) -> str:
    """
    Categorize flare evidence.

    Thresholds are deliberately descriptive and
    should not be interpreted as probabilities.
    """

    if not matched:
        return "none"

    if not np.isfinite(score):
        return "insufficient"

    if score >= 0.75:
        return "strong"

    if score >= 0.50:
        return "moderate"

    return "weak"


# ============================================================
# MAIN ENRICHMENT
# ============================================================

def build_flare_evidence(
    matches: pd.DataFrame,
    flare_sources: pd.DataFrame,
    max_distance_km: float = 5.0,
) -> pd.DataFrame:
    """
    Enrich Group 1 flare matching results with flare metadata
    and generate an event-level flare evidence score.

    Group 1 matching remains the source of truth for:
        - matched_flare_id
        - nearest distance
        - match strength

    This module adds:
        - flare metadata
        - normalized component scores
        - evidence score/category
    """

    validate_flare_evidence_input(
        matches,
        flare_sources,
    )

    result = matches.copy()

    # --------------------------------------------------------
    # Normalize match ID
    # --------------------------------------------------------

    result["matched_flare_id"] = (
        result["matched_flare_id"]
        .astype("string")
        .str.strip()
    )

    # --------------------------------------------------------
    # Select metadata
    # --------------------------------------------------------

    metadata = flare_sources[
        REQUIRED_FLARE_COLUMNS
    ].copy()

    metadata = metadata.rename(
        columns={
            "country": "flare_country",
            "first_year": "flare_first_year",
            "last_year": "flare_last_year",
            "field_type": "flare_field_type",
            "field_name": "flare_field_name",
            "field_operator": "flare_field_operator",
            "location_type": "flare_location_type",
            "flare_level": "flare_level",
        }
    )

    # --------------------------------------------------------
    # Enrichment join
    # --------------------------------------------------------

    result = result.merge(
        metadata,
        how="left",
        left_on="matched_flare_id",
        right_on="flare_id",
        sort=False,
        validate="many_to_one",
    )

    result.drop(
        columns=["flare_id"],
        inplace=True,
        errors="ignore",
    )

    # --------------------------------------------------------
    # Match flag normalization
    # --------------------------------------------------------

    result["flare_match_found"] = (
        result["flare_match_found"]
        .fillna(False)
        .astype(bool)
    )

    # --------------------------------------------------------
    # Component scores
    # --------------------------------------------------------

    distance_values = pd.to_numeric(
        result["nearest_flare_distance_km"],
        errors="coerce",
    )

    result["flare_distance_score"] = [
        _distance_score(
            distance,
            max_distance_km=max_distance_km,
        )
        if matched
        else 0.0
        for distance, matched in zip(
            distance_values,
            result["flare_match_found"],
        )
    ]

    result["flare_type_score"] = [
        _field_type_score(value)
        if matched
        else 0.0
        for value, matched in zip(
            result["flare_field_type"],
            result["flare_match_found"],
        )
    ]

    result["flare_level_score"] = [
        _flare_level_score(value)
        if matched
        else 0.0
        for value, matched in zip(
            result["flare_level"],
            result["flare_match_found"],
        )
    ]

    # --------------------------------------------------------
    # Evidence score
    # --------------------------------------------------------

    result["flare_evidence_score"] = [
        calculate_flare_evidence_score(
            distance_km=distance,
            match_strength=strength,
            field_type=field_type,
            flare_level=level,
            max_distance_km=max_distance_km,
        )
        if matched
        else 0.0
        for distance, strength, field_type, level, matched
        in zip(
            result["nearest_flare_distance_km"],
            result["flare_match_strength"],
            result["flare_field_type"],
            result["flare_level"],
            result["flare_match_found"],
        )
    ]

    # --------------------------------------------------------
    # Evidence category
    # --------------------------------------------------------

    result["flare_evidence_category"] = [
        categorize_flare_evidence(
            score,
            matched,
        )
        for score, matched in zip(
            result["flare_evidence_score"],
            result["flare_match_found"],
        )
    ]

    # --------------------------------------------------------
    # Restore exact output schema
    # --------------------------------------------------------

    result = result[
        OUTPUT_COLUMNS
    ].copy()

    # --------------------------------------------------------
    # Preserve input event order
    # --------------------------------------------------------

    result.reset_index(drop=True, inplace=True)

    return result


# ============================================================
# SUMMARY
# ============================================================

def summarize_flare_evidence(
    df: pd.DataFrame,
) -> dict:
    """
    Generate QA summary statistics.
    """

    validate_flare_evidence_output(df)

    matched = df[
        df["flare_match_found"]
    ].copy()

    return {
        "total_events": int(len(df)),
        "matched_events": int(len(matched)),
        "unmatched_events": int(
            (~df["flare_match_found"]).sum()
        ),
        "match_rate": float(
            df["flare_match_found"].mean()
        ),
        "strong_evidence": int(
            (df["flare_evidence_category"] == "strong").sum()
        ),
        "moderate_evidence": int(
            (df["flare_evidence_category"] == "moderate").sum()
        ),
        "weak_evidence": int(
            (df["flare_evidence_category"] == "weak").sum()
        ),
        "mean_evidence_score_matched": (
            float(
                matched["flare_evidence_score"].mean()
            )
            if len(matched) > 0
            else 0.0
        ),
        "median_distance_km_matched": (
            float(
                matched["nearest_flare_distance_km"].median()
            )
            if len(matched) > 0
            else np.nan
        ),
    }


# ============================================================
# END
# ============================================================