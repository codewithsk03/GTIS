"use client";

import React, { useEffect, useRef } from "react";
import L from "leaflet";
import type { EvacuationPlan, FacilityPOI, FireEvent } from "@/types/gtis";

interface GisMapProps {
  events: FireEvent[];
  selectedEvent: FireEvent | null;
  onSelectEvent: (ev: FireEvent) => void;
  industrialFacilities: FacilityPOI[];
  fireStations: FacilityPOI[];
  policeStations: FacilityPOI[];
  safeZones: FacilityPOI[];
  userLat: number;
  userLon: number;
  evacuation: EvacuationPlan | null;
  onMapClick?: (lat: number, lon: number) => void;
}

const FIRE_COLORS: Record<string, string> = {
  industrial_fire: "#ef4444",
  vegetation_fire: "#f97316",
  agricultural_burning: "#eab308",
  persistent_thermal_source: "#06b6d4",
};

export default function GisMap({
  events,
  selectedEvent,
  onSelectEvent,
  industrialFacilities,
  fireStations,
  policeStations,
  safeZones,
  userLat,
  userLon,
  evacuation,
  onMapClick,
}: GisMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerRef = useRef<L.LayerGroup | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = L.map(containerRef.current, {
      center: [22.3642, 78.5],
      zoom: 5,
      zoomControl: true,
    });

    const osmStreet = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors | GTIS SIH26162",
      maxZoom: 19,
    });

    const esriSatellite = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      {
        attribution: "Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics | GTIS",
        maxZoom: 19,
      }
    );

    esriSatellite.addTo(map);

    L.control
      .layers(
        {
          "🛰️ Satellite Imagery": esriSatellite,
          "🗺️ OpenStreetMap Street": osmStreet,
        },
        {},
        { position: "topright" }
      )
      .addTo(map);

    map.on("click", (e: L.LeafletMouseEvent) => {
      if (onMapClick) onMapClick(e.latlng.lat, e.latlng.lng);
    });

    layerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    const group = layerRef.current;
    if (!map || !group) return;

    group.clearLayers();

    // Industrial Facilities
    industrialFacilities.forEach((fac) => {
      L.circleMarker([fac.lat, fac.lon], {
        radius: 5,
        color: "#94a3b8",
        fillColor: "#475569",
        fillOpacity: 0.7,
        weight: 1,
      })
        .bindPopup(`<b>🏭 ${fac.name}</b><br/>Type: ${fac.type}<br/>${fac.city || ""}`)
        .addTo(group);
    });

    // Fire Stations
    fireStations.forEach((fs) => {
      L.circleMarker([fs.lat, fs.lon], {
        radius: 6,
        color: "#fca5a5",
        fillColor: "#dc2626",
        fillOpacity: 0.9,
        weight: 2,
      })
        .bindPopup(`<b>🚒 ${fs.name}</b><br/>Phone: ${fs.phone}`)
        .addTo(group);
    });

    // Police Stations
    policeStations.forEach((ps) => {
      L.circleMarker([ps.lat, ps.lon], {
        radius: 6,
        color: "#93c5fd",
        fillColor: "#2563eb",
        fillOpacity: 0.9,
        weight: 2,
      })
        .bindPopup(`<b>🚓 ${ps.name}</b><br/>Phone: ${ps.phone}`)
        .addTo(group);
    });

    // Safe Zones
    safeZones.forEach((sz) => {
      L.circleMarker([sz.lat, sz.lon], {
        radius: 6,
        color: "#6ee7b7",
        fillColor: "#10b981",
        fillOpacity: 0.9,
        weight: 2,
      })
        .bindPopup(`<b>🛡️ ${sz.name}</b><br/>Safe Assembly Zone`)
        .addTo(group);
    });

    // Fire Events + 100m & 500m Geofences
    events.forEach((ev) => {
      const color = FIRE_COLORS[ev.fire_type] || "#ef4444";
      const isSelected = selectedEvent?.event_id === ev.event_id;

      // 500m warning ring
      L.circle([ev.latitude, ev.longitude], {
        radius: 500,
        color: "#f59e0b",
        fillColor: "#f59e0b",
        fillOpacity: 0.08,
        weight: 1.2,
        dashArray: "5, 5",
      }).addTo(group);

      // 100m critical ring
      L.circle([ev.latitude, ev.longitude], {
        radius: 100,
        color: "#ef4444",
        fillColor: "#ef4444",
        fillOpacity: 0.22,
        weight: 2,
      }).addTo(group);

      const marker = L.circleMarker([ev.latitude, ev.longitude], {
        radius: isSelected ? 12 : 9,
        color: "#ffffff",
        fillColor: color,
        fillOpacity: 0.95,
        weight: isSelected ? 3 : 2,
      }).addTo(group);

      marker.on("click", () => onSelectEvent(ev));
      marker.bindTooltip(
        `${ev.location_name} (${ev.fire_type.replace(/_/g, " ")}) — ${ev.thermal_density_mw_km2} MW/km²`,
        { direction: "top" }
      );
    });

    // User Marker
    L.circleMarker([userLat, userLon], {
      radius: 8,
      color: "#ffffff",
      fillColor: "#3b82f6",
      fillOpacity: 1,
      weight: 2.5,
    })
      .bindPopup("<b>📍 Your Location</b>")
      .addTo(group);

    // Evacuation Route Polyline
    if (evacuation && evacuation.waypoints.length >= 2) {
      const latlngs = evacuation.waypoints.map((w) => [w.lat, w.lon] as [number, number]);
      L.polyline(latlngs, {
        color: "#10b981",
        weight: 4,
        dashArray: "8, 6",
      }).addTo(group);
    }
  }, [
    events,
    selectedEvent,
    industrialFacilities,
    fireStations,
    policeStations,
    safeZones,
    userLat,
    userLon,
    evacuation,
    onSelectEvent,
  ]);

  // Pan to selected event when changed
  useEffect(() => {
    if (mapRef.current && selectedEvent) {
      mapRef.current.setView([selectedEvent.latitude, selectedEvent.longitude], 15, {
        animate: true,
      });
    }
  }, [selectedEvent?.event_id]);

  return <div ref={containerRef} style={{ width: "100%", height: "100%", minHeight: 480, borderRadius: 12 }} />;
}
