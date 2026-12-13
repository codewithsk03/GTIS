"""
GTIS Geofencing & Emergency Dispatch Engine.

Implements:
- 100m Radius (CRITICAL ZONE): Identifies the closest registered user to the fire,
  triggers an automated emergency call/dispatch from that user's phone number to the
  nearest Fire Station and Police Station, and computes an offline-capable safest
  evacuation route.
- 500m Radius (WARNING ZONE): Does NOT trigger a phone call; sends fire location,
  thermal density, fire type, and offline-capable safest evacuation route.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from backend.data_pipeline.osm_geodata import (
    FIRE_STATIONS,
    POLICE_STATIONS,
    compute_safest_evacuation,
    find_nearest,
    haversine_meters,
)


class GeofencingEmergencyEngine:
    """In-memory user registry + proximity evaluator + dispatch audit log."""

    def __init__(self) -> None:
        self.users: Dict[str, Dict[str, Any]] = {
            "USR-DEMO-01": {
                "user_id": "USR-DEMO-01",
                "name": "Field Responder (Closest Demo)",
                "phone": "+91-9876543210",
                "latitude": 22.3646,
                "longitude": 69.8599,
                "consent_accepted": True,
                "offline_cached": True,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
            "USR-DEMO-02": {
                "user_id": "USR-DEMO-02",
                "name": "Plant Shift Supervisor",
                "phone": "+91-9811122233",
                "latitude": 22.3668,
                "longitude": 69.8615,
                "consent_accepted": True,
                "offline_cached": True,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        }
        self.dispatch_log: List[Dict[str, Any]] = []

    def register_user(
        self,
        user_id: str,
        name: str,
        phone: str,
        latitude: float,
        longitude: float,
        consent_accepted: bool = True,
    ) -> Dict[str, Any]:
        record = {
            "user_id": user_id,
            "name": name,
            "phone": phone,
            "latitude": float(latitude),
            "longitude": float(longitude),
            "consent_accepted": bool(consent_accepted),
            "offline_cached": True,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.users[user_id] = record
        return record

    def evaluate_fire_proximity(
        self,
        fire_event: Dict[str, Any],
        override_user_lat: float | None = None,
        override_user_lon: float | None = None,
        override_user_phone: str | None = None,
    ) -> Dict[str, Any]:
        """
        Evaluate all registered users against an active fire event.
        Returns 100m critical-zone dispatches (closest user calls Fire + Police)
        and 500m warning-zone evacuation alerts (no phone call).
        """
        fire_lat = float(fire_event["latitude"])
        fire_lon = float(fire_event["longitude"])
        wind_dir = float(fire_event.get("weather", {}).get("wind_direction_deg", 240.0))

        nearest_fire_stn = find_nearest(fire_lat, fire_lon, FIRE_STATIONS)
        nearest_police_stn = find_nearest(fire_lat, fire_lon, POLICE_STATIONS)

        candidates = list(self.users.values())
        if override_user_lat is not None and override_user_lon is not None:
            candidates = [
                {
                    "user_id": "USR-ACTIVE",
                    "name": "Active Browser User",
                    "phone": override_user_phone or "+91-9876543210",
                    "latitude": float(override_user_lat),
                    "longitude": float(override_user_lon),
                    "consent_accepted": True,
                }
            ] + [u for u in candidates if u["user_id"] != "USR-ACTIVE"]

        critical_100m: List[Dict[str, Any]] = []
        warning_500m: List[Dict[str, Any]] = []

        for user in candidates:
            if not user.get("consent_accepted", True):
                continue
            dist_m = haversine_meters(fire_lat, fire_lon, user["latitude"], user["longitude"])
            evac = compute_safest_evacuation(
                user["latitude"], user["longitude"], fire_lat, fire_lon, wind_dir
            )

            if dist_m <= 100.0:
                critical_100m.append(
                    {
                        "user": user,
                        "distance_m": round(dist_m, 1),
                        "zone": "CRITICAL_100M",
                        "evacuation": evac,
                    }
                )
            elif dist_m <= 500.0:
                warning_500m.append(
                    {
                        "user": user,
                        "distance_m": round(dist_m, 1),
                        "zone": "WARNING_500M",
                        "call_triggered": False,
                        "alert_message": (
                            f"FIRE ALERT ({round(dist_m)}m away): {fire_event.get('fire_type_label', 'Thermal Fire')} "
                            f"detected at {fire_event.get('location_name')}. "
                            f"Density: {fire_event.get('thermal_density_mw_km2')} MW/km2. "
                            f"Evacuate {evac['direction_cardinal']} toward {evac['target']['name']}."
                        ),
                        "evacuation": evac,
                    }
                )

        critical_100m.sort(key=lambda x: x["distance_m"])
        dispatches_created: List[Dict[str, Any]] = []

        # Only the SINGLE CLOSEST user within 100m triggers the automated Fire + Police call
        if critical_100m:
            closest = critical_100m[0]
            caller_phone = closest["user"]["phone"]
            dispatch = {
                "dispatch_id": f"DSP-{len(self.dispatch_log) + 1:04d}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event_id": fire_event.get("event_id"),
                "fire_location": fire_event.get("location_name"),
                "fire_type": fire_event.get("fire_type"),
                "thermal_density_mw_km2": fire_event.get("thermal_density_mw_km2"),
                "closest_user_id": closest["user"]["user_id"],
                "closest_user_name": closest["user"]["name"],
                "caller_phone": caller_phone,
                "distance_to_fire_m": closest["distance_m"],
                "call_triggered": True,
                "targets_called": [
                    {
                        "agency": "FIRE_STATION",
                        "name": nearest_fire_stn.get("name"),
                        "phone": nearest_fire_stn.get("phone"),
                        "distance_km": nearest_fire_stn.get("distance_km"),
                        "status": "AUTO_DISPATCHED_VIA_USER_NUMBER",
                    },
                    {
                        "agency": "POLICE_STATION",
                        "name": nearest_police_stn.get("name"),
                        "phone": nearest_police_stn.get("phone"),
                        "distance_km": nearest_police_stn.get("distance_km"),
                        "status": "AUTO_DISPATCHED_VIA_USER_NUMBER",
                    },
                ],
                "evacuation": closest["evacuation"],
            }
            self.dispatch_log.insert(0, dispatch)
            self.dispatch_log = self.dispatch_log[:50]
            dispatches_created.append(dispatch)

        return {
            "event_id": fire_event.get("event_id"),
            "nearest_fire_station": nearest_fire_stn,
            "nearest_police_station": nearest_police_stn,
            "critical_100m_users": critical_100m,
            "warning_500m_users": warning_500m,
            "dispatches_created": dispatches_created,
        }
