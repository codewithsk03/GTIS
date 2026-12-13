"use client";

import React, { useEffect, useRef } from "react";
import type { EvacuationPlan, FacilityPOI, FireEvent } from "@/types/gtis";

interface OfflineEvacuationMapProps {
  fire: FireEvent;
  userLat: number;
  userLon: number;
  evacuation: EvacuationPlan;
  nearestFireStation?: FacilityPOI | null;
  nearestPoliceStation?: FacilityPOI | null;
  userDistanceM: number;
}

export default function OfflineEvacuationMap({
  fire,
  userLat,
  userLon,
  evacuation,
  nearestFireStation,
  nearestPoliceStation,
  userDistanceM,
}: OfflineEvacuationMapProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;

    // Background radar grid
    ctx.fillStyle = "#060b14";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(56, 189, 248, 0.12)";
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 36) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = 0; y < h; y += 36) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Project lat/lon to canvas coordinates centered on midpoint
    const points = [
      { lat: fire.latitude, lon: fire.longitude },
      { lat: userLat, lon: userLon },
      ...evacuation.waypoints.map((wp) => ({ lat: wp.lat, lon: wp.lon })),
    ];

    const lats = points.map((p) => p.lat);
    const lons = points.map((p) => p.lon);
    const minLat = Math.min(...lats) - 0.004;
    const maxLat = Math.max(...lats) + 0.004;
    const minLon = Math.min(...lons) - 0.004;
    const maxLon = Math.max(...lons) + 0.004;

    const pad = 48;
    const toX = (lon: number) =>
      pad + ((lon - minLon) / Math.max(0.001, maxLon - minLon)) * (w - pad * 2);
    const toY = (lat: number) =>
      h - pad - ((lat - minLat) / Math.max(0.001, maxLat - minLat)) * (h - pad * 2);

    const fx = toX(fire.longitude);
    const fy = toY(fire.latitude);
    const ux = toX(userLon);
    const uy = toY(userLat);

    // Approximate pixel scale for 100m & 500m
    const pxPerDegLat = (h - pad * 2) / Math.max(0.001, maxLat - minLat);
    const r100 = Math.max(18, (100 / 111000) * pxPerDegLat);
    const r500 = Math.max(48, (500 / 111000) * pxPerDegLat);

    // 500m Warning Zone
    ctx.beginPath();
    ctx.arc(fx, fy, r500, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(245, 158, 11, 0.12)";
    ctx.fill();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.setLineDash([]);

    // 100m Critical Zone
    ctx.beginPath();
    ctx.arc(fx, fy, r100, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(239, 68, 68, 0.25)";
    ctx.fill();
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // Evacuation Route
    if (evacuation.waypoints.length >= 2) {
      ctx.beginPath();
      evacuation.waypoints.forEach((wp, idx) => {
        const px = toX(wp.lon);
        const py = toY(wp.lat);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 3.5;
      ctx.stroke();
    }

    // Safe Zone Target
    const sx = toX(evacuation.target.lon);
    const sy = toY(evacuation.target.lat);
    ctx.beginPath();
    ctx.arc(sx, sy, 10, 0, Math.PI * 2);
    ctx.fillStyle = "#10b981";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#6ee7b7";
    ctx.font = "bold 11px sans-serif";
    ctx.fillText(`SAFE ZONE (${evacuation.direction_cardinal})`, sx + 13, sy + 4);

    // Fire Epicenter
    ctx.beginPath();
    ctx.arc(fx, fy, 10, 0, Math.PI * 2);
    ctx.fillStyle = "#ef4444";
    ctx.fill();
    ctx.strokeStyle = "#fef2f2";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#fca5a5";
    ctx.font = "bold 11px sans-serif";
    ctx.fillText(`FIRE (${fire.thermal_density_mw_km2} MW/km2)`, fx + 13, fy - 4);

    // User Location
    ctx.beginPath();
    ctx.arc(ux, uy, 8, 0, Math.PI * 2);
    ctx.fillStyle = "#3b82f6";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#93c5fd";
    ctx.font = "bold 11px sans-serif";
    ctx.fillText(`YOU (${Math.round(userDistanceM)}m)`, ux + 12, uy + 4);
  }, [fire, userLat, userLon, evacuation, userDistanceM]);

  return (
    <div style={{ background: "#0b1220", border: "1px solid #1e293b", borderRadius: 12, padding: 14 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
        <div>
          <span style={{ fontSize: 11, fontWeight: 700, color: "#10b981", letterSpacing: 1 }}>
            OFFLINE TACTICAL EVACUATION MAP (ZERO INTERNET REQUIRED)
          </span>
          <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 2 }}>
            Cached in IndexedDB/ServiceWorker • Heading {evacuation.direction_cardinal} ({evacuation.bearing_deg}°) →{" "}
            <strong style={{ color: "#f1f5f9" }}>{evacuation.target.name}</strong>
          </div>
        </div>
        <span
          style={{
            padding: "4px 10px",
            borderRadius: 999,
            fontSize: 11,
            fontWeight: 700,
            background: userDistanceM <= 100 ? "rgba(239,68,68,0.2)" : "rgba(245,158,11,0.2)",
            color: userDistanceM <= 100 ? "#fca5a5" : "#fcd34d",
            border: `1px solid ${userDistanceM <= 100 ? "#ef4444" : "#f59e0b"}`,
          }}
        >
          {userDistanceM <= 100 ? "CRITICAL ≤100m" : userDistanceM <= 500 ? "WARNING ≤500m" : `${Math.round(userDistanceM)}m AWAY`}
        </span>
      </div>

      <canvas
        ref={canvasRef}
        width={680}
        height={340}
        style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid #1e293b" }}
      />

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginTop: 10, fontSize: 12 }}>
        <div style={{ background: "#0f172a", padding: 10, borderRadius: 8, border: "1px solid #1e293b" }}>
          <div style={{ color: "#94a3b8", fontSize: 11 }}>Nearest Fire Station</div>
          <div style={{ fontWeight: 600, marginTop: 2 }}>{nearestFireStation?.name || "Cached Local Fire Unit"}</div>
          {nearestFireStation?.phone && (
            <a href={`tel:${nearestFireStation.phone}`} style={{ color: "#fca5a5", fontSize: 12 }}>
              📞 {nearestFireStation.phone}
            </a>
          )}
        </div>
        <div style={{ background: "#0f172a", padding: 10, borderRadius: 8, border: "1px solid #1e293b" }}>
          <div style={{ color: "#94a3b8", fontSize: 11 }}>Nearest Police Station</div>
          <div style={{ fontWeight: 600, marginTop: 2 }}>{nearestPoliceStation?.name || "Cached Local Police Post"}</div>
          {nearestPoliceStation?.phone && (
            <a href={`tel:${nearestPoliceStation.phone}`} style={{ color: "#93c5fd", fontSize: 12 }}>
              📞 {nearestPoliceStation.phone}
            </a>
          )}
        </div>
      </div>
    </div>
  );
}
