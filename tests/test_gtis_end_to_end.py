"""
End-to-end verification tests for GTIS (SIH26162).
Tests:
1. Group 3 ML model loading & multi-class inference
2. 100m Critical Zone auto-dispatch (closest user calls Fire & Police)
3. 500m Warning Zone alert (NO phone call triggered, offline evacuation route returned)
4. Offline bundle completeness
"""

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_health_and_initial_events():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True

    ev = client.get("/api/events")
    assert ev.status_code == 200
    assert ev.json()["count"] >= 6


def test_100m_critical_auto_call_dispatch():
    # Simulate industrial fire 55m away from user
    res = client.post(
        "/api/events/simulate",
        json={
            "latitude": 22.3642,
            "longitude": 69.8595,
            "location_name": "Jamnagar Test Tank Fire",
            "frp": 195.0,
            "persistence_score": 0.08,
            "ndvi": 0.05,
            "dnbr": 0.52,
            "user_lat": 22.3646,
            "user_lon": 69.8597,
            "user_phone": "+91-9876543210",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["event"]["fire_type"] == "industrial_fire"
    assert data["event"]["thermal_density_mw_km2"] > 0
    dispatches = data["proximity"]["dispatches_created"]
    assert len(dispatches) == 1
    assert dispatches[0]["call_triggered"] is True
    assert dispatches[0]["caller_phone"] == "+91-9876543210"
    agencies = {t["agency"] for t in dispatches[0]["targets_called"]}
    assert agencies == {"FIRE_STATION", "POLICE_STATION"}


def test_500m_warning_no_call_triggered():
    # Simulate fire ~320m away from user (between 100m and 500m)
    res = client.post(
        "/api/alerts/evaluate-proximity",
        json={
            "user_lat": 22.3670,
            "user_lon": 69.8595,
            "user_phone": "+91-9111122222",
        },
    )
    assert res.status_code == 200
    data = res.json()
    prox = data["proximity"]
    # User at 320m should be in warning_500m_users with call_triggered=False
    w_users = [u for u in prox["warning_500m_users"] if u["user"]["phone"] == "+91-9111122222"]
    assert len(w_users) == 1
    assert w_users[0]["call_triggered"] is False
    assert "evacuation" in w_users[0]


def test_offline_bundle():
    res = client.get("/api/offline-bundle")
    assert res.status_code == 200
    b = res.json()
    assert len(b["fire_stations"]) >= 5
    assert len(b["police_stations"]) >= 5
    assert len(b["safe_zones"]) >= 5
