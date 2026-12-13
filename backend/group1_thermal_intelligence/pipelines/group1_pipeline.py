"""
Group 1 Thermal Intelligence Pipeline.

Transforms raw satellite thermal hotspot observations (NASA FIRMS VIIRS / MODIS)
into clustered thermal events with intensity, thermal density (MW/km2),
persistence, baseline deviation, and severity features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class Group1PipelineResult:
    """Output container for Group 1 thermal event intelligence."""

    events: pd.DataFrame
    total_observations: int
    total_events: int


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    )
    return float(2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


class Group1Pipeline:
    """
    Clusters raw thermal observations into events and computes Group 1
    intensity, spatial density, persistence, and anomaly features.
    """

    def __init__(self, spatial_radius_km: float = 2.0) -> None:
        self.spatial_radius_km = spatial_radius_km
        self.last_result: Optional[Group1PipelineResult] = None

    def run(self, observations_df: pd.DataFrame) -> Group1PipelineResult:
        if observations_df is None or observations_df.empty:
            empty = pd.DataFrame()
            res = Group1PipelineResult(events=empty, total_observations=0, total_events=0)
            self.last_result = res
            return res

        df = observations_df.copy()
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")

        # If event_id is already provided, aggregate by event_id; otherwise cluster spatially
        if "event_id" not in df.columns:
            df["event_id"] = self._assign_spatial_clusters(df)

        grouped_rows = []
        for event_id, grp in df.groupby("event_id", sort=False):
            frp_vals = pd.to_numeric(grp.get("frp", pd.Series([15.0] * len(grp))), errors="coerce").fillna(15.0)
            bright_vals = pd.to_numeric(grp.get("brightness", pd.Series([330.0] * len(grp))), errors="coerce").fillna(330.0)
            conf_vals = pd.to_numeric(grp.get("confidence_score", pd.Series([0.75] * len(grp))), errors="coerce").fillna(0.75)

            lat_mean = float(grp["latitude"].mean())
            lon_mean = float(grp["longitude"].mean())
            obs_count = int(len(grp))

            # Estimate spatial footprint (km2) from coordinate spread or VIIRS 375m pixel area (0.14 km2)
            lat_span_km = max(0.375, float(grp["latitude"].max() - grp["latitude"].min()) * 111.0)
            lon_span_km = max(0.375, float(grp["longitude"].max() - grp["longitude"].min()) * 111.0 * np.cos(np.radians(lat_mean)))
            footprint_km2 = float(max(0.14 * obs_count, lat_span_km * lon_span_km))

            mean_frp = float(frp_vals.mean())
            max_frp = float(frp_vals.max())
            total_frp = float(frp_vals.sum())
            thermal_density_mw_km2 = float(total_frp / max(footprint_km2, 0.14))

            if "timestamp" in grp.columns and grp["timestamp"].notna().any():
                ts_min = grp["timestamp"].min()
                ts_max = grp["timestamp"].max()
                duration_hours = float(max(0.5, (ts_max - ts_min).total_seconds() / 3600.0))
                active_days = int(grp["timestamp"].dt.date.nunique())
            else:
                duration_hours = 1.0
                active_days = 1

            # Persistence & anomaly heuristics when historical baseline isn't pre-attached
            persistence_score = float(
                grp["persistence_score"].iloc[0]
                if "persistence_score" in grp.columns
                else np.clip((active_days / 30.0) * 0.6 + (obs_count / 40.0) * 0.4, 0.0, 1.0)
            )
            frp_zscore = float(
                grp["frp_deviation_z"].iloc[0]
                if "frp_deviation_z" in grp.columns
                else np.clip((max_frp - 25.0) / 35.0, -2.0, 8.0)
            )
            severity_score = float(
                np.clip(
                    0.40 * np.tanh(max_frp / 120.0)
                    + 0.30 * np.tanh(thermal_density_mw_km2 / 150.0)
                    + 0.30 * float(conf_vals.mean()),
                    0.0,
                    1.0,
                )
            )

            grouped_rows.append(
                {
                    "event_id": str(event_id),
                    "latitude": lat_mean,
                    "longitude": lon_mean,
                    "observation_count": obs_count,
                    "active_days": active_days,
                    "duration_hours": duration_hours,
                    "mean_frp": mean_frp,
                    "max_frp": max_frp,
                    "total_frp": total_frp,
                    "mean_brightness": float(bright_vals.mean()),
                    "max_brightness": float(bright_vals.max()),
                    "confidence_score": float(conf_vals.mean()),
                    "spatial_footprint_km2": footprint_km2,
                    "thermal_density_mw_km2": thermal_density_mw_km2,
                    "persistence_score": persistence_score,
                    "frp_deviation_z": frp_zscore,
                    "severity_score": severity_score,
                    "first_seen": str(grp["timestamp"].min()) if "timestamp" in grp.columns else "",
                    "last_seen": str(grp["timestamp"].max()) if "timestamp" in grp.columns else "",
                }
            )

        events_df = pd.DataFrame(grouped_rows)
        res = Group1PipelineResult(
            events=events_df,
            total_observations=len(df),
            total_events=len(events_df),
        )
        self.last_result = res
        return res

    def _assign_spatial_clusters(self, df: pd.DataFrame) -> list[str]:
        """Simple greedy spatial clustering within spatial_radius_km."""
        clusters: list[tuple[float, float, str]] = []
        assigned: list[str] = []
        for _, row in df.iterrows():
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            matched_id = None
            for clat, clon, cid in clusters:
                if _haversine_km(lat, lon, clat, clon) <= self.spatial_radius_km:
                    matched_id = cid
                    break
            if matched_id is None:
                matched_id = f"EVT-{len(clusters) + 1:04d}"
                clusters.append((lat, lon, matched_id))
            assigned.append(matched_id)
        return assigned
