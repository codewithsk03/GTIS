"""
GTIS Unified FastAPI Backend (SIH26162).

Combines:
- Group 1 Thermal Intelligence Pipeline
- Group 2 Context Intelligence (OSM Industrial, Flaring, Land-Use, Weather, Wildfire)
- Group 3 AI/ML Classification, Thermal Density, Anomaly & Explainability
- Group 4 Satellite Spectral Evidence Pipeline
- 100m / 500m Geofencing Emergency Dispatch & Offline Evacuation Bundle
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.data_pipeline.firms_loader import get_live_demo_events
from backend.data_pipeline.osm_geodata import (
    FIRE_STATIONS,
    INDUSTRIAL_FACILITIES,
    POLICE_STATIONS,
    SAFE_ZONES,
    compute_safest_evacuation,
    fetch_weather_context,
    find_nearest,
    haversine_meters,
)
from backend.geofencing.emergency_engine import GeofencingEmergencyEngine
from backend.group1_thermal_intelligence.pipelines.group1_pipeline import Group1Pipeline
from backend.group3_classification.classifier import Group3ThermalClassifier
from backend.group4_evidence_intelligence.pipelines.group4_pipeline import Group4Pipeline


app = FastAPI(
    title="GTIS — Geospatial Thermal Intelligence System (SIH26162)",
    version="1.0.0",
    description="AI-Based Industrial Fire & Thermal Source Detection + Offline Emergency Geofencing",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = Group3ThermalClassifier()
geofence_engine = GeofencingEmergencyEngine()
group1_pipeline = Group1Pipeline()
group4_pipeline = Group4Pipeline()

# In-memory store of active classified events (seeded with live India thermal events)
_initial_df = get_live_demo_events()
ACTIVE_EVENTS: List[Dict[str, Any]] = classifier.predict_events(_initial_df)


# ---------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------

class SimulateFireRequest(BaseModel):
    latitude: float
    longitude: float
    location_name: str = "Simulated Thermal Incident"
    frp: float = Field(default=165.0, ge=1.0, le=2000.0)
    persistence_score: float = Field(default=0.10, ge=0.0, le=1.0)
    ndvi: float = Field(default=0.08, ge=-1.0, le=1.0)
    dnbr: float = Field(default=0.48, ge=-1.0, le=2.0)
    user_lat: Optional[float] = None
    user_lon: Optional[float] = None
    user_phone: Optional[str] = "+91-9876543210"


class RegisterUserRequest(BaseModel):
    user_id: str = "USR-ACTIVE"
    name: str = "Citizen / Responder"
    phone: str = "+91-9876543210"
    latitude: float
    longitude: float
    consent_accepted: bool = True


class ProximityCheckRequest(BaseModel):
    event_id: Optional[str] = None
    user_lat: float
    user_lon: float
    user_phone: str = "+91-9876543210"


# ---------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------

@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "system": "GTIS-SIH26162",
        "team": "Runtime Terror (SIH-S-B2-192)",
        "active_events": len(ACTIVE_EVENTS),
        "models_loaded": True,
        "classifier_accuracy": classifier.metrics.get("classifier", {}).get("test_accuracy"),
    }


@app.get("/api/events")
def list_events() -> Dict[str, Any]:
    return {
        "count": len(ACTIVE_EVENTS),
        "events": ACTIVE_EVENTS,
    }


@app.get("/api/model/metrics")
def get_model_metrics() -> Dict[str, Any]:
    return classifier.metrics


@app.get("/api/facilities")
def get_facilities() -> Dict[str, Any]:
    return {
        "industrial_facilities": INDUSTRIAL_FACILITIES,
        "fire_stations": FIRE_STATIONS,
        "police_stations": POLICE_STATIONS,
        "safe_zones": SAFE_ZONES,
    }


@app.get("/api/offline-bundle")
def get_offline_bundle() -> Dict[str, Any]:
    """
    Compact bundle cached by the PWA Service Worker & IndexedDB
    so maps, safe zones, fire/police stations, and active alerts work offline.
    """
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "events": ACTIVE_EVENTS,
        "industrial_facilities": INDUSTRIAL_FACILITIES,
        "fire_stations": FIRE_STATIONS,
        "police_stations": POLICE_STATIONS,
        "safe_zones": SAFE_ZONES,
    }


@app.post("/api/users/register")
def register_user(req: RegisterUserRequest) -> Dict[str, Any]:
    user = geofence_engine.register_user(
        user_id=req.user_id,
        name=req.name,
        phone=req.phone,
        latitude=req.latitude,
        longitude=req.longitude,
        consent_accepted=req.consent_accepted,
    )
    return {"status": "registered", "user": user}


@app.post("/api/events/simulate")
def simulate_fire(req: SimulateFireRequest) -> Dict[str, Any]:
    """
    Runs full Group 1 -> Group 2 -> Group 4 -> Group 3 ML inference
    at any coordinate, then evaluates 100m/500m geofencing & emergency dispatch.
    """
    nearest_fac = find_nearest(req.latitude, req.longitude, INDUSTRIAL_FACILITIES)
    fac_dist_km = float(nearest_fac.get("distance_km", 25.0))
    fac_prox = float(np.exp(-fac_dist_km / 1.5))
    weather = fetch_weather_context(req.latitude, req.longitude)

    raw_obs = pd.DataFrame(
        [
            {
                "event_id": f"GTIS-SIM-{uuid.uuid4().hex[:6].upper()}",
                "location_name": req.location_name,
                "latitude": req.latitude,
                "longitude": req.longitude,
                "frp": req.frp,
                "brightness": 340.0 + min(90.0, req.frp * 0.35),
                "confidence_score": 0.93,
                "persistence_score": req.persistence_score,
                "frp_deviation_z": float(np.clip((req.frp - 25.0) / 30.0, 0.0, 7.5)),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ]
    )

    g1 = group1_pipeline.run(raw_obs).events
    g4 = group4_pipeline.run(
        pd.DataFrame(
            [
                {
                    "event_id": g1["event_id"].iloc[0],
                    "ndvi": req.ndvi,
                    "ndbi": 0.36 if fac_dist_km < 3.0 else -0.15,
                    "nbr": -0.32,
                    "dnbr": req.dnbr,
                    "cloud_cover": 0.12,
                    "smoke_plume_score": 0.86 if req.frp > 60 else 0.35,
                }
            ]
        )
    ).evidence

    merged = g1.merge(g4, on="event_id")
    merged["location_name"] = req.location_name
    merged["facility_distance_km"] = fac_dist_km
    merged["facility_proximity_score"] = fac_prox
    merged["facility_density_5km"] = 4 if fac_dist_km < 5.0 else 0
    merged["industrial_zone_context_score"] = float(np.clip(fac_prox * 1.1, 0.05, 0.98))
    merged["flare_distance_km"] = max(1.5, fac_dist_km + 1.2)
    merged["flare_proximity_score"] = float(np.exp(-merged["flare_distance_km"].iloc[0] / 3.0))
    merged["flare_anomaly_score"] = 0.85 if req.persistence_score < 0.3 else 0.15
    merged["industrial_context_signal"] = float(np.clip(fac_prox, 0.05, 0.96))
    merged["natural_context_signal"] = float(np.clip(max(0.05, req.ndvi), 0.05, 0.95))
    merged["temperature_c"] = weather["temperature_c"]
    merged["relative_humidity"] = weather["relative_humidity"]
    merged["wind_speed_mps"] = weather["wind_speed_mps"]
    merged["fire_weather_score"] = weather["fire_weather_score"]
    merged["agricultural_burning_probability"] = 0.05 if fac_dist_km < 5.0 else 0.18
    merged["forest_fire_evidence_score"] = float(np.clip(req.ndvi * 1.1, 0.02, 0.95))

    classified = classifier.predict_events(merged)[0]
    ACTIVE_EVENTS.insert(0, classified)
    ACTIVE_EVENTS[:] = ACTIVE_EVENTS[:25]

    proximity = geofence_engine.evaluate_fire_proximity(
        classified,
        override_user_lat=req.user_lat,
        override_user_lon=req.user_lon,
        override_user_phone=req.user_phone,
    )

    return {
        "event": classified,
        "proximity": proximity,
    }


@app.post("/api/alerts/evaluate-proximity")
def evaluate_proximity(req: ProximityCheckRequest) -> Dict[str, Any]:
    target_event = None
    if req.event_id:
        for ev in ACTIVE_EVENTS:
            if ev["event_id"] == req.event_id:
                target_event = ev
                break
    if target_event is None and ACTIVE_EVENTS:
        # Pick closest active event to user
        target_event = min(
            ACTIVE_EVENTS,
            key=lambda e: haversine_meters(req.user_lat, req.user_lon, e["latitude"], e["longitude"]),
        )
    if target_event is None:
        return {"status": "no_active_events"}

    result = geofence_engine.evaluate_fire_proximity(
        target_event,
        override_user_lat=req.user_lat,
        override_user_lon=req.user_lon,
        override_user_phone=req.user_phone,
    )
    evac = compute_safest_evacuation(
        req.user_lat,
        req.user_lon,
        target_event["latitude"],
        target_event["longitude"],
        target_event.get("weather", {}).get("wind_direction_deg", 240.0),
    )
    dist_m = haversine_meters(req.user_lat, req.user_lon, target_event["latitude"], target_event["longitude"])
    return {
        "event": target_event,
        "user_distance_m": round(dist_m, 1),
        "evacuation": evac,
        "proximity": result,
    }


@app.get("/api/alerts/dispatch-log")
def get_dispatch_log() -> Dict[str, Any]:
    return {
        "count": len(geofence_engine.dispatch_log),
        "dispatches": geofence_engine.dispatch_log,
    }
