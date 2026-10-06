"""
Satellite imagery source definitions for THERMO-GUARD.

This module defines supported satellite imagery/data providers and
their metadata. It does not download imagery.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class SatelliteSource:
    """
    Metadata describing a satellite imagery source.
    """

    source_id: str
    name: str
    provider: str
    platform: str
    sensor: str
    spatial_resolution_m: int
    temporal_coverage_start: str
    temporal_coverage_end: str
    optical: bool
    thermal: bool
    multispectral: bool
    access_type: str
    description: str


SATELLITE_SOURCES: Dict[str, SatelliteSource] = {
    "sentinel_2": SatelliteSource(
        source_id="sentinel_2",
        name="Sentinel-2",
        provider="European Space Agency / Copernicus",
        platform="Sentinel-2",
        sensor="MSI",
        spatial_resolution_m=10,
        temporal_coverage_start="2015-06-23",
        temporal_coverage_end="present",
        optical=True,
        thermal=False,
        multispectral=True,
        access_type="public",
        description=(
            "Multispectral optical imagery useful for land-cover, "
            "vegetation and visual context around thermal events."
        ),
    ),
    "sentinel_3": SatelliteSource(
        source_id="sentinel_3",
        name="Sentinel-3",
        provider="European Space Agency / Copernicus",
        platform="Sentinel-3",
        sensor="SLSTR",
        spatial_resolution_m=500,
        temporal_coverage_start="2016-10-16",
        temporal_coverage_end="present",
        optical=True,
        thermal=True,
        multispectral=True,
        access_type="public",
        description=(
            "Multispectral and thermal Earth observation data "
            "useful for regional thermal and environmental context."
        ),
    ),
    "landsat_8": SatelliteSource(
        source_id="landsat_8",
        name="Landsat 8",
        provider="NASA / USGS",
        platform="Landsat 8",
        sensor="OLI/TIRS",
        spatial_resolution_m=30,
        temporal_coverage_start="2013-02-11",
        temporal_coverage_end="present",
        optical=True,
        thermal=True,
        multispectral=True,
        access_type="public",
        description=(
            "Multispectral and thermal imagery useful for "
            "higher-resolution historical context."
        ),
    ),
    "landsat_9": SatelliteSource(
        source_id="landsat_9",
        name="Landsat 9",
        provider="NASA / USGS",
        platform="Landsat 9",
        sensor="OLI-2/TIRS-2",
        spatial_resolution_m=30,
        temporal_coverage_start="2021-10-31",
        temporal_coverage_end="present",
        optical=True,
        thermal=True,
        multispectral=True,
        access_type="public",
        description=(
            "Multispectral and thermal imagery for detailed "
            "contextual analysis of detected thermal events."
        ),
    ),
}


def get_satellite_source(source_id: str) -> SatelliteSource:
    """
    Return metadata for a specific satellite source.
    """

    if source_id not in SATELLITE_SOURCES:
        raise ValueError(
            f"Unknown satellite source: {source_id}. "
            f"Available sources: {list(SATELLITE_SOURCES)}"
        )

    return SATELLITE_SOURCES[source_id]


def list_satellite_sources() -> List[SatelliteSource]:
    """
    Return all registered satellite sources.
    """

    return list(SATELLITE_SOURCES.values())


def filter_satellite_sources(
    *,
    optical: Optional[bool] = None,
    thermal: Optional[bool] = None,
    multispectral: Optional[bool] = None,
) -> List[SatelliteSource]:
    """
    Filter registered satellite sources by capabilities.
    """

    sources = list_satellite_sources()

    if optical is not None:
        sources = [
            source
            for source in sources
            if source.optical == optical
        ]

    if thermal is not None:
        sources = [
            source
            for source in sources
            if source.thermal == thermal
        ]

    if multispectral is not None:
        sources = [
            source
            for source in sources
            if source.multispectral == multispectral
        ]

    return sources


def validate_satellite_sources() -> None:
    """
    Validate the satellite source registry.
    """

    if not SATELLITE_SOURCES:
        raise ValueError("Satellite source registry is empty.")

    for source_id, source in SATELLITE_SOURCES.items():

        if source_id != source.source_id:
            raise ValueError(
                f"Registry key mismatch for {source_id}."
            )

        if not source.name:
            raise ValueError(
                f"Missing name for {source_id}."
            )

        if source.spatial_resolution_m <= 0:
            raise ValueError(
                f"Invalid spatial resolution for {source_id}."
            )

        if not source.temporal_coverage_start:
            raise ValueError(
                f"Missing temporal coverage start for {source_id}."
            )

        if source.access_type not in {
            "public",
            "restricted",
            "commercial",
        }:
            raise ValueError(
                f"Invalid access type for {source_id}: "
                f"{source.access_type}"
            )

    print("Satellite source registry validation: PASS")