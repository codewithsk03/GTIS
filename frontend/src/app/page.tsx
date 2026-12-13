"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import dynamic from "next/dynamic";
import OfflineEvacuationMap from "@/components/OfflineEvacuationMap";
import type { DispatchRecord, EvacuationPlan, FacilityPOI, FireEvent } from "@/types/gtis";

const GisMap = dynamic(() => import("@/components/GisMap"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

function haversineMeters(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const R = 6371000;
  const p1 = (lat1 * Math.PI) / 180;
  const p2 = (lat2 * Math.PI) / 180;
  const dp = ((lat2 - lat1) * Math.PI) / 180;
  const dl = ((lon2 - lon1) * Math.PI) / 180;
  const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(Math.min(1, Math.max(0, a))));
}

function computeLocalOfflineEvacuation(
  userLat: number,
  userLon: number,
  fireLat: number,
  fireLon: number,
  safeZones: FacilityPOI[]
): EvacuationPlan {
  let dlat = userLat - fireLat;
  let dlon = userLon - fireLon;
  const norm = Math.hypot(dlat, dlon);
  if (norm < 1e-6) {
    dlat = 0.7;
    dlon = 0.7;
  } else {
    dlat /= norm;
    dlon /= norm;
  }
  const wpLat = Number((fireLat + dlat * 0.0065).toFixed(6));
  const wpLon = Number((fireLon + dlon * 0.0065).toFixed(6));

  let bestZone: FacilityPOI | null = null;
  let bestDist = Infinity;
  for (const sz of safeZones) {
    const d = haversineMeters(userLat, userLon, sz.lat, sz.lon);
    if (d < bestDist && haversineMeters(fireLat, fireLon, sz.lat, sz.lon) > 600) {
      bestDist = d;
      bestZone = sz;
    }
  }
  const target: FacilityPOI =
    !bestZone || bestDist > 5000
      ? {
          id: "SZ-OFFLINE-UPWIND",
          name: "Upwind Safe Assembly Point (700m clear)",
          lat: wpLat,
          lon: wpLon,
          distance_m: Math.round(haversineMeters(userLat, userLon, wpLat, wpLon)),
        }
      : { ...bestZone, distance_m: Math.round(bestDist) };

  const bearing =
    ((Math.atan2(target.lon - userLon, target.lat - userLat) * 180) / Math.PI + 360) % 360;
  const cardinals = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const cardinal = cardinals[Math.floor((bearing + 22.5) / 45) % 8];

  return {
    target,
    bearing_deg: Number(bearing.toFixed(1)),
    direction_cardinal: cardinal,
    waypoints: [
      { lat: userLat, lon: userLon, label: "You" },
      { lat: wpLat, lon: wpLon, label: "Clear Waypoint" },
      { lat: target.lat, lon: target.lon, label: target.name },
    ],
  };
}

export default function HomePage() {
  const [events, setEvents] = useState<FireEvent[]>([]);
  const [selectedEvent, setSelectedEvent] = useState<FireEvent | null>(null);
  const [industrialFacilities, setIndustrialFacilities] = useState<FacilityPOI[]>([]);
  const [fireStations, setFireStations] = useState<FacilityPOI[]>([]);
  const [policeStations, setPoliceStations] = useState<FacilityPOI[]>([]);
  const [safeZones, setSafeZones] = useState<FacilityPOI[]>([]);
  const [dispatches, setDispatches] = useState<DispatchRecord[]>([]);
  const [metrics, setMetrics] = useState<Record<string, any> | null>(null);

  const [userLat, setUserLat] = useState<number>(22.3646);
  const [userLon, setUserLon] = useState<number>(69.8599);
  const [gpsStatus, setGpsStatus] = useState<string>("Demo GPS (Click 📍 Live GPS)");
  const [userPhone, setUserPhone] = useState<string>("+91-9876543210");
  const [consentAccepted, setConsentAccepted] = useState<boolean>(false);
  const [offlineSim, setOfflineSim] = useState<boolean>(false);
  const [browserOffline, setBrowserOffline] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<"xai" | "emergency" | "model">("xai");
  const [statusBanner, setStatusBanner] = useState<string>("");

  const isOffline = offlineSim || browserOffline;

  const loadData = useCallback(async () => {
    try {
      const [bundleRes, dispRes, metRes] = await Promise.all([
        fetch(`${API_BASE}/api/offline-bundle`),
        fetch(`${API_BASE}/api/alerts/dispatch-log`),
        fetch(`${API_BASE}/api/model/metrics`),
      ]);
      if (bundleRes.ok) {
        const bundle = await bundleRes.json();
        localStorage.setItem("gtis_offline_bundle", JSON.stringify(bundle));
        setEvents(bundle.events || []);
        setIndustrialFacilities(bundle.industrial_facilities || []);
        setFireStations(bundle.fire_stations || []);
        setPoliceStations(bundle.police_stations || []);
        setSafeZones(bundle.safe_zones || []);
        if (bundle.events?.length && !selectedEvent) {
          setSelectedEvent(bundle.events[0]);
        }
      }
      if (dispRes.ok) {
        const d = await dispRes.json();
        setDispatches(d.dispatches || []);
      }
      if (metRes.ok) {
        setMetrics(await metRes.json());
      }
    } catch {
      const cached = localStorage.getItem("gtis_offline_bundle");
      if (cached) {
        const bundle = JSON.parse(cached);
        setEvents(bundle.events || []);
        setIndustrialFacilities(bundle.industrial_facilities || []);
        setFireStations(bundle.fire_stations || []);
        setPoliceStations(bundle.police_stations || []);
        setSafeZones(bundle.safe_zones || []);
        if (bundle.events?.length) setSelectedEvent(bundle.events[0]);
      }
    }
  }, [selectedEvent]);

  useEffect(() => {
    setBrowserOffline(!navigator.onLine);
    const onOnline = () => setBrowserOffline(false);
    const onOffline = () => setBrowserOffline(true);
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);

    const savedConsent = localStorage.getItem("gtis_consent") === "true";
    setConsentAccepted(savedConsent);
    loadData();

    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
    };
  }, []);

  const startLiveGps = useCallback(() => {
    if (!("geolocation" in navigator)) {
      setGpsStatus("Geolocation unsupported in browser");
      return;
    }
    setGpsStatus("Acquiring Live GPS...");
    navigator.geolocation.watchPosition(
      (pos) => {
        const lat = Number(pos.coords.latitude.toFixed(6));
        const lon = Number(pos.coords.longitude.toFixed(6));
        setUserLat(lat);
        setUserLon(lon);
        setGpsStatus(`Live GPS (±${Math.round(pos.coords.accuracy)}m)`);
        fetch(`${API_BASE}/api/users/register`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            user_id: "USR-ACTIVE",
            name: "Live GPS User",
            phone: userPhone,
            latitude: lat,
            longitude: lon,
            consent_accepted: true,
          }),
        }).catch(() => {});
      },
      (err) => {
        setGpsStatus(`GPS Denied/Unavailable (${err.message})`);
      },
      { enableHighAccuracy: true, maximumAge: 5000, timeout: 10000 }
    );
  }, [userPhone]);

  const handleAcceptProtection = async () => {
    setConsentAccepted(true);
    localStorage.setItem("gtis_consent", "true");
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }
    if ("Notification" in window && Notification.permission === "default") {
      Notification.requestPermission().catch(() => {});
    }
    startLiveGps();
    setStatusBanner("Background Protection, Live GPS & Offline Map Cache Activated! Works even if net is off.");
  };

  const simulateProximityFire = async (distanceMeters: number) => {
    // Offset fire from user's location by exact distanceMeters
    const dLat = distanceMeters / 111000;
    const fireLat = Number((userLat - dLat).toFixed(6));
    const fireLon = userLon;
    setStatusBanner(`Simulating fire ${distanceMeters}m from your location...`);
    setActiveTab("emergency");

    try {
      const res = await fetch(`${API_BASE}/api/events/simulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          latitude: fireLat,
          longitude: fireLon,
          location_name:
            distanceMeters <= 100
              ? `Critical Industrial Leak (${distanceMeters}m away)`
              : `Nearby Thermal Fire (${distanceMeters}m away)`,
          frp: distanceMeters <= 100 ? 195 : 135,
          persistence_score: 0.08,
          ndvi: 0.09,
          dnbr: 0.52,
          user_lat: userLat,
          user_lon: userLon,
          user_phone: userPhone,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setSelectedEvent(data.event);
        await loadData();
        if (distanceMeters <= 100) {
          setStatusBanner(
            `CRITICAL (${distanceMeters}m): Auto-called nearest Fire Station & Police using ${userPhone}! Offline evacuation route ready.`
          );
        } else {
          setStatusBanner(
            `WARNING (${distanceMeters}m): No phone call triggered. Sent fire density + safest evacuation map.`
          );
        }
      }
    } catch {
      setStatusBanner("Running in Offline Mode — using cached local fire & evacuation map.");
    }
  };

  const userDistanceM = useMemo(() => {
    if (!selectedEvent) return 9999;
    return haversineMeters(userLat, userLon, selectedEvent.latitude, selectedEvent.longitude);
  }, [selectedEvent, userLat, userLon]);

  const evacuation = useMemo(() => {
    if (!selectedEvent) return null;
    return computeLocalOfflineEvacuation(
      userLat,
      userLon,
      selectedEvent.latitude,
      selectedEvent.longitude,
      safeZones
    );
  }, [selectedEvent, userLat, userLon, safeZones]);

  const nearestFireStation = useMemo(() => {
    if (!selectedEvent || !fireStations.length) return null;
    return fireStations.reduce((best, cur) =>
      haversineMeters(selectedEvent.latitude, selectedEvent.longitude, cur.lat, cur.lon) <
      haversineMeters(selectedEvent.latitude, selectedEvent.longitude, best.lat, best.lon)
        ? cur
        : best
    );
  }, [selectedEvent, fireStations]);

  const nearestPoliceStation = useMemo(() => {
    if (!selectedEvent || !policeStations.length) return null;
    return policeStations.reduce((best, cur) =>
      haversineMeters(selectedEvent.latitude, selectedEvent.longitude, cur.lat, cur.lon) <
      haversineMeters(selectedEvent.latitude, selectedEvent.longitude, best.lat, best.lon)
        ? cur
        : best
    );
  }, [selectedEvent, policeStations]);

  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column", background: "#070b14" }}>
      {/* Top Command Header */}
      <header
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          padding: "12px 20px",
          background: "#0f172a",
          borderBottom: "1px solid #1e293b",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span style={{ fontSize: 18, fontWeight: 800, letterSpacing: 0.4 }}>
              🔥 GTIS — Geospatial Thermal Intelligence System
            </span>
            <span
              style={{
                fontSize: 11,
                fontWeight: 700,
                padding: "2px 8px",
                borderRadius: 999,
                background: "rgba(59,130,246,0.18)",
                color: "#93c5fd",
                border: "1px solid rgba(59,130,246,0.4)",
              }}
            >
              SIH26162 • Team Runtime Terror
            </span>
          </div>
          <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 2 }}>
            AI-Based Industrial Fire &amp; Persistent Thermal Source Detection + Offline 100m/500m Evacuation
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <button
            onClick={startLiveGps}
            style={{
              padding: "7px 12px",
              borderRadius: 8,
              border: "1px solid #3b82f6",
              background: "rgba(59,130,246,0.16)",
              color: "#93c5fd",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
            }}
            title={`Current: ${userLat}, ${userLon}`}
          >
            📍 {gpsStatus}
          </button>

          <button
            onClick={() => setOfflineSim((v) => !v)}
            style={{
              padding: "7px 12px",
              borderRadius: 8,
              border: `1px solid ${isOffline ? "#10b981" : "#334155"}`,
              background: isOffline ? "rgba(16,185,129,0.18)" : "#1e293b",
              color: isOffline ? "#6ee7b7" : "#e2e8f0",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {isOffline ? "📡 OFFLINE MODE ACTIVE (NET OFF)" : "🌐 Online Mode (Click to Test Offline)"}
          </button>

          {!consentAccepted ? (
            <button
              onClick={handleAcceptProtection}
              className="pulse-critical"
              style={{
                padding: "8px 14px",
                borderRadius: 8,
                border: "none",
                background: "#ef4444",
                color: "#fff",
                fontSize: 12,
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              🛡️ Accept Cookies &amp; Enable Background Offline Protection
            </button>
          ) : (
            <span
              style={{
                padding: "7px 12px",
                borderRadius: 8,
                background: "rgba(16,185,129,0.15)",
                border: "1px solid rgba(16,185,129,0.4)",
                color: "#6ee7b7",
                fontSize: 12,
                fontWeight: 600,
              }}
            >
              ✅ Background PWA &amp; Offline Cache Ready
            </span>
          )}
        </div>
      </header>

      {statusBanner && (
        <div
          style={{
            padding: "8px 20px",
            background: "rgba(59,130,246,0.14)",
            borderBottom: "1px solid rgba(59,130,246,0.3)",
            fontSize: 12,
            color: "#bfdbfe",
            display: "flex",
            justifyContent: "space-between",
          }}
        >
          <span>{statusBanner}</span>
          <button
            onClick={() => setStatusBanner("")}
            style={{ background: "none", border: "none", color: "#93c5fd", cursor: "pointer" }}
          >
            ✕
          </button>
        </div>
      )}

      {/* Main Grid */}
      <main
        style={{
          flex: 1,
          display: "grid",
          gridTemplateColumns: "1.45fr 1fr",
          gap: 14,
          padding: 14,
        }}
      >
        {/* Left: GIS Map OR Offline Tactical Map */}
        <section style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div
            style={{
              flex: 1,
              background: "#0f172a",
              border: "1px solid #1e293b",
              borderRadius: 12,
              padding: 10,
              minHeight: 500,
            }}
          >
            {isOffline && selectedEvent && evacuation ? (
              <OfflineEvacuationMap
                fire={selectedEvent}
                userLat={userLat}
                userLon={userLon}
                evacuation={evacuation}
                nearestFireStation={nearestFireStation}
                nearestPoliceStation={nearestPoliceStation}
                userDistanceM={userDistanceM}
              />
            ) : (
              <GisMap
                events={events}
                selectedEvent={selectedEvent}
                onSelectEvent={setSelectedEvent}
                industrialFacilities={industrialFacilities}
                fireStations={fireStations}
                policeStations={policeStations}
                safeZones={safeZones}
                userLat={userLat}
                userLon={userLon}
                evacuation={evacuation}
              />
            )}
          </div>

          {/* Active Events Strip */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
              gap: 10,
            }}
          >
            {events.slice(0, 6).map((ev) => {
              const active = selectedEvent?.event_id === ev.event_id;
              return (
                <button
                  key={ev.event_id}
                  onClick={() => setSelectedEvent(ev)}
                  style={{
                    textAlign: "left",
                    padding: 10,
                    borderRadius: 10,
                    background: active ? "#1e293b" : "#0f172a",
                    border: `1px solid ${active ? "#3b82f6" : "#1e293b"}`,
                    color: "#f1f5f9",
                    cursor: "pointer",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span
                      style={{
                        fontWeight: 700,
                        color:
                          ev.fire_type === "industrial_fire"
                            ? "#fca5a5"
                            : ev.fire_type === "persistent_thermal_source"
                            ? "#67e8f9"
                            : "#fdba74",
                      }}
                    >
                      {ev.fire_type.replace(/_/g, " ").toUpperCase()}
                    </span>
                    <span style={{ color: "#94a3b8" }}>Risk {ev.risk_score}</span>
                  </div>
                  <div style={{ fontSize: 13, fontWeight: 600, marginTop: 4 }}>{ev.location_name}</div>
                  <div style={{ fontSize: 11, color: "#94a3b8", marginTop: 3 }}>
                    Density: <strong style={{ color: "#e2e8f0" }}>{ev.thermal_density_mw_km2} MW/km²</strong> • FRP{" "}
                    {ev.max_frp} MW
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {/* Right: Intelligence, Emergency Geofencing & Model Metrics */}
        <section
          style={{
            background: "#0f172a",
            border: "1px solid #1e293b",
            borderRadius: 12,
            padding: 14,
            display: "flex",
            flexDirection: "column",
            gap: 12,
          }}
        >
          {/* Tabs */}
          <div style={{ display: "flex", gap: 8 }}>
            {(
              [
                ["xai", "🧠 AI Detection & XAI"],
                ["emergency", "🚨 100m/500m Geofencing"],
                ["model", "📊 Trained ML Models"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                onClick={() => setActiveTab(id)}
                style={{
                  flex: 1,
                  padding: "8px 10px",
                  borderRadius: 8,
                  border: `1px solid ${activeTab === id ? "#3b82f6" : "#1e293b"}`,
                  background: activeTab === id ? "rgba(59,130,246,0.18)" : "#0b1220",
                  color: activeTab === id ? "#93c5fd" : "#94a3b8",
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                {label}
              </button>
            ))}
          </div>

          {activeTab === "xai" && selectedEvent && (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ background: "#0b1220", padding: 12, borderRadius: 10, border: "1px solid #1e293b" }}>
                <div style={{ fontSize: 11, color: "#94a3b8" }}>{selectedEvent.event_id}</div>
                <div style={{ fontSize: 16, fontWeight: 700, marginTop: 2 }}>{selectedEvent.location_name}</div>
                <div style={{ display: "flex", gap: 8, marginTop: 8, flexWrap: "wrap" }}>
                  <span
                    style={{
                      padding: "4px 10px",
                      borderRadius: 999,
                      fontSize: 11,
                      fontWeight: 700,
                      background: "rgba(239,68,68,0.18)",
                      color: "#fca5a5",
                    }}
                  >
                    {selectedEvent.fire_type_label}
                  </span>
                  <span
                    style={{
                      padding: "4px 10px",
                      borderRadius: 999,
                      fontSize: 11,
                      fontWeight: 700,
                      background: "rgba(16,185,129,0.16)",
                      color: "#6ee7b7",
                    }}
                  >
                    Confidence {(selectedEvent.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8 }}>
                <div style={{ background: "#0b1220", padding: 10, borderRadius: 8 }}>
                  <div style={{ fontSize: 11, color: "#94a3b8" }}>Thermal Density</div>
                  <div style={{ fontSize: 16, fontWeight: 700, color: "#fbbf24" }}>
                    {selectedEvent.thermal_density_mw_km2} MW/km²
                  </div>
                  <div style={{ fontSize: 11, color: "#94a3b8" }}>{selectedEvent.density_category}</div>
                </div>
                <div style={{ background: "#0b1220", padding: 10, borderRadius: 8 }}>
                  <div style={{ fontSize: 11, color: "#94a3b8" }}>Risk Score</div>
                  <div style={{ fontSize: 16, fontWeight: 700, color: "#ef4444" }}>
                    {selectedEvent.risk_score}/100
                  </div>
                  <div style={{ fontSize: 11, color: "#94a3b8" }}>{selectedEvent.risk_level}</div>
                </div>
                <div style={{ background: "#0b1220", padding: 10, borderRadius: 8 }}>
                  <div style={{ fontSize: 11, color: "#94a3b8" }}>Persistence</div>
                  <div style={{ fontSize: 16, fontWeight: 700, color: "#06b6d4" }}>
                    {(selectedEvent.persistence_score * 100).toFixed(0)}%
                  </div>
                  <div style={{ fontSize: 11, color: "#94a3b8" }}>Max FRP {selectedEvent.max_frp} MW</div>
                </div>
              </div>

              <div style={{ background: "#0b1220", padding: 12, borderRadius: 10, border: "1px solid #1e293b" }}>
                <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 8 }}>
                  Explainable AI (Why This Classification?)
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {selectedEvent.explainability.map((ex, i) => (
                    <div
                      key={i}
                      style={{
                        padding: 8,
                        borderRadius: 8,
                        background: "#0f172a",
                        borderLeft: "3px solid #3b82f6",
                        fontSize: 12,
                      }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                        <span>{ex.feature}</span>
                        <span style={{ color: "#93c5fd" }}>
                          {ex.value} ({ex.impact})
                        </span>
                      </div>
                      <div style={{ color: "#94a3b8", marginTop: 2 }}>{ex.summary}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {activeTab === "emergency" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ background: "#0b1220", padding: 12, borderRadius: 10, border: "1px solid #1e293b" }}>
                <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 8 }}>
                  Live 100m vs 500m Geofencing Simulator
                </div>
                <label style={{ fontSize: 11, color: "#94a3b8" }}>Your Registered Phone (for closest-user 100m call)</label>
                <input
                  value={userPhone}
                  onChange={(e) => setUserPhone(e.target.value)}
                  style={{
                    width: "100%",
                    marginTop: 4,
                    marginBottom: 10,
                    padding: "7px 10px",
                    borderRadius: 6,
                    border: "1px solid #334155",
                    background: "#0f172a",
                    color: "#f1f5f9",
                    fontSize: 12,
                  }}
                />
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                  <button
                    onClick={() => simulateProximityFire(65)}
                    style={{
                      padding: "9px 10px",
                      borderRadius: 8,
                      border: "none",
                      background: "#dc2626",
                      color: "#fff",
                      fontSize: 12,
                      fontWeight: 700,
                      cursor: "pointer",
                    }}
                  >
                    🚨 Simulate Fire 65m Away (≤100m Auto-Call)
                  </button>
                  <button
                    onClick={() => simulateProximityFire(320)}
                    style={{
                      padding: "9px 10px",
                      borderRadius: 8,
                      border: "1px solid #f59e0b",
                      background: "rgba(245,158,11,0.18)",
                      color: "#fcd34d",
                      fontSize: 12,
                      fontWeight: 700,
                      cursor: "pointer",
                    }}
                  >
                    ⚠️ Simulate Fire 320m Away (≤500m Map Only)
                  </button>
                </div>
              </div>

              {selectedEvent && evacuation && (
                <>
                  <div
                    style={{
                      background: "rgba(16,185,129,0.12)",
                      border: "1px solid rgba(16,185,129,0.45)",
                      borderRadius: 10,
                      padding: 12,
                      fontSize: 12,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ fontWeight: 800, color: "#6ee7b7", fontSize: 13 }}>
                        🧭 EVACUATION DIRECTION: HEAD {evacuation.direction_cardinal} ({evacuation.bearing_deg}°)
                      </span>
                      <span style={{ color: "#cbd5e1", fontWeight: 600 }}>
                        {evacuation.target.distance_m}m • ~{Math.max(1, Math.ceil((evacuation.target.distance_m || 500) / 80))} min walk
                      </span>
                    </div>
                    <div style={{ color: "#e2e8f0", marginTop: 6, lineHeight: 1.45 }}>
                      1. Move away from <b>{selectedEvent.location_name}</b> ({Math.round(userDistanceM)}m from you) toward{" "}
                      <b>{evacuation.direction_cardinal}</b>.<br />
                      2. Target Safe Zone: <b>{evacuation.target.name}</b> ({evacuation.target.lat}, {evacuation.target.lon}).
                    </div>
                  </div>
                  <OfflineEvacuationMap
                    fire={selectedEvent}
                    userLat={userLat}
                    userLon={userLon}
                    evacuation={evacuation}
                    nearestFireStation={nearestFireStation}
                    nearestPoliceStation={nearestPoliceStation}
                    userDistanceM={userDistanceM}
                  />
                </>
              )}

              <div style={{ background: "#0b1220", padding: 12, borderRadius: 10, border: "1px solid #1e293b" }}>
                <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6 }}>
                  100m Automated Call Dispatch Log ({dispatches.length})
                </div>
                {dispatches.length === 0 ? (
                  <div style={{ fontSize: 12, color: "#94a3b8" }}>
                    No 100m critical dispatches yet. Click &ldquo;Simulate Fire 65m Away&rdquo; to test auto-calling Fire &amp; Police.
                  </div>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 8, maxHeight: 190, overflowY: "auto" }}>
                    {dispatches.map((d) => (
                      <div key={d.dispatch_id} style={{ padding: 8, borderRadius: 8, background: "#0f172a", fontSize: 11 }}>
                        <div style={{ fontWeight: 700, color: "#fca5a5" }}>
                          {d.dispatch_id} • Caller: {d.caller_phone} ({d.distance_to_fire_m}m from fire)
                        </div>
                        <div style={{ color: "#cbd5e1", marginTop: 2 }}>
                          Called: {d.targets_called.map((t) => `${t.name} (${t.phone})`).join(" & ")}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {activeTab === "model" && metrics && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ background: "#0b1220", padding: 12, borderRadius: 10, border: "1px solid #1e293b" }}>
                <div style={{ fontSize: 12, fontWeight: 700 }}>Trained Group 3 ML Ensemble</div>
                <div style={{ fontSize: 11, color: "#94a3b8", marginTop: 2 }}>
                  {metrics.classifier?.model_type} • {metrics.dataset_size} multi-source events • {metrics.feature_count} features
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8, marginTop: 10 }}>
                  <div style={{ background: "#0f172a", padding: 8, borderRadius: 8 }}>
                    <div style={{ fontSize: 10, color: "#94a3b8" }}>Test Accuracy</div>
                    <div style={{ fontSize: 16, fontWeight: 700, color: "#10b981" }}>
                      {((metrics.classifier?.test_accuracy || 0) * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div style={{ background: "#0f172a", padding: 8, borderRadius: 8 }}>
                    <div style={{ fontSize: 10, color: "#94a3b8" }}>5-Fold CV F1</div>
                    <div style={{ fontSize: 16, fontWeight: 700, color: "#3b82f6" }}>
                      {((metrics.classifier?.cv_macro_f1_mean || 0) * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div style={{ background: "#0f172a", padding: 8, borderRadius: 8 }}>
                    <div style={{ fontSize: 10, color: "#94a3b8" }}>Density R²</div>
                    <div style={{ fontSize: 16, fontWeight: 700, color: "#fbbf24" }}>
                      {metrics.density_regressor?.r2_score}
                    </div>
                  </div>
                </div>
              </div>

              <div style={{ background: "#0b1220", padding: 12, borderRadius: 10, border: "1px solid #1e293b" }}>
                <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 8 }}>Top Learned Feature Importances</div>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {(metrics.top_features || []).slice(0, 8).map((f: any) => (
                    <div key={f.feature} style={{ fontSize: 11 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
                        <span>{f.feature}</span>
                        <span style={{ color: "#93c5fd" }}>{(f.importance * 100).toFixed(1)}%</span>
                      </div>
                      <div style={{ height: 6, background: "#1e293b", borderRadius: 999 }}>
                        <div
                          style={{
                            height: "100%",
                            width: `${Math.min(100, f.importance * 450)}%`,
                            background: "#3b82f6",
                            borderRadius: 999,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
