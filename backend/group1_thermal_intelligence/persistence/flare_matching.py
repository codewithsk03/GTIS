from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


REQUIRED_EVENT_COLUMNS = [
    "event_id",
    "mean_latitude",
    "mean_longitude",
]

REQUIRED_FLARE_COLUMNS = [
    "flare_id",
    "latitude",
    "longitude",
]


def validate_flare_matching_input(
    events: pd.DataFrame,
    flare_sources: pd.DataFrame,
) -> None:
    """Validate event and known-flare-source inputs."""

    missing_events = [
        col for col in REQUIRED_EVENT_COLUMNS
        if col not in events.columns
    ]

    missing_flares = [
        col for col in REQUIRED_FLARE_COLUMNS
        if col not in flare_sources.columns
    ]

    if missing_events:
        raise ValueError(
            f"Missing event columns: {missing_events}"
        )

    if missing_flares:
        raise ValueError(
            f"Missing flare-source columns: {missing_flares}"
        )

    if events["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id found")

    if flare_sources["flare_id"].duplicated().any():
        raise ValueError("Duplicate flare_id found")


def _haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Calculate great-circle distance in kilometers."""

    earth_radius_km = 6371.0088

    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad)
        * np.cos(lat2_rad)
        * np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(a))


def match_flare_sources(
    events: pd.DataFrame,
    flare_sources: pd.DataFrame,
    match_radius_km: float = 5.0,
) -> pd.DataFrame:
    """
    Match each thermal event to its nearest known flare source.

    A match is considered present when the nearest known flare
    source is within match_radius_km.

    This indicates spatial proximity/evidence only; it does not
    prove that the thermal event itself is a gas flare.
    """

    validate_flare_matching_input(events, flare_sources)

    if match_radius_km <= 0:
        raise ValueError("match_radius_km must be greater than zero")

    event_ids = events["event_id"].to_numpy()

    event_lat = pd.to_numeric(
        events["mean_latitude"],
        errors="coerce",
    ).to_numpy(dtype=float)

    event_lon = pd.to_numeric(
        events["mean_longitude"],
        errors="coerce",
    ).to_numpy(dtype=float)

    flare_lat = pd.to_numeric(
        flare_sources["latitude"],
        errors="coerce",
    ).to_numpy(dtype=float)

    flare_lon = pd.to_numeric(
        flare_sources["longitude"],
        errors="coerce",
    ).to_numpy(dtype=float)

    valid_flare = (
        np.isfinite(flare_lat)
        & np.isfinite(flare_lon)
    )

    flare_ids = flare_sources["flare_id"].to_numpy()

    flare_lat = flare_lat[valid_flare]
    flare_lon = flare_lon[valid_flare]
    flare_ids = flare_ids[valid_flare]

    output = pd.DataFrame(
        {
            "event_id": event_ids,
            "flare_match_found": False,
            "matched_flare_id": None,
            "nearest_flare_distance_km": np.nan,
            "flare_match_strength": "none",
        }
    )

    if len(flare_lat) == 0:
        return output

    valid_event = (
        np.isfinite(event_lat)
        & np.isfinite(event_lon)
    )

    valid_indices = np.flatnonzero(valid_event)

    if len(valid_indices) == 0:
        return output

    # Process events in chunks to avoid creating a huge
    # event × flare distance matrix in memory.
    chunk_size = 10_000

    for start in range(0, len(valid_indices), chunk_size):
        idx = valid_indices[start:start + chunk_size]

        e_lat = event_lat[idx][:, None]
        e_lon = event_lon[idx][:, None]

        f_lat = flare_lat[None, :]
        f_lon = flare_lon[None, :]

        distances = _haversine_km(
            e_lat,
            e_lon,
            f_lat,
            f_lon,
        )

        nearest_idx = np.argmin(distances, axis=1)
        nearest_distance = distances[
            np.arange(len(idx)),
            nearest_idx,
        ]

        matched = nearest_distance <= match_radius_km

        output_indices = idx[matched]
        source_indices = nearest_idx[matched]

        output.loc[
            output_indices,
            "flare_match_found",
        ] = True

        output.loc[
            output_indices,
            "matched_flare_id",
        ] = flare_ids[source_indices]

        output.loc[
            output_indices,
            "nearest_flare_distance_km",
        ] = nearest_distance[matched]

        # Stronger evidence for closer spatial matches.
        distances_matched = nearest_distance[matched]

        strength = np.select(
            [
                distances_matched <= 1.0,
                distances_matched <= 3.0,
                distances_matched <= match_radius_km,
            ],
            [
                "strong",
                "moderate",
                "weak",
            ],
            default="none",
        )

        output.loc[
            output_indices,
            "flare_match_strength",
        ] = strength

    return output


def validate_flare_matching_output(
    output: pd.DataFrame,
    expected_rows: Optional[int] = None,
) -> None:
    """Validate flare-matching output."""

    required_columns = [
        "event_id",
        "flare_match_found",
        "matched_flare_id",
        "nearest_flare_distance_km",
        "flare_match_strength",
    ]

    missing = [
        col for col in required_columns
        if col not in output.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if expected_rows is not None:
        if len(output) != expected_rows:
            raise ValueError(
                f"Row count mismatch: expected "
                f"{expected_rows}, got {len(output)}"
            )

    if output["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id found")

    valid_strengths = {
        "none",
        "weak",
        "moderate",
        "strong",
    }

    if not set(
        output["flare_match_strength"].dropna().unique()
    ).issubset(valid_strengths):
        raise ValueError(
            "Unexpected flare_match_strength found"
        )

    matched = output["flare_match_found"]

    if not pd.api.types.is_bool_dtype(matched):
        raise ValueError(
            "flare_match_found must be boolean"
        )

    distances = output["nearest_flare_distance_km"]

    if (distances.dropna() < 0).any():
        raise ValueError(
            "Negative flare distance found"
        )

    matched_without_distance = (
        matched
        & distances.isna()
    )

    if matched_without_distance.any():
        raise ValueError(
            "Matched events must have a flare distance"
        )

    print("Flare-matching output validation: PASS")