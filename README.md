# GTIS — Geospatial Thermal Intelligence System (SIH26162)

**Team:** Runtime Terror (`SIH-S-B2-192`)  
**Problem Statement:** `SIH26162` — *AI-Based Industrial Fire & Thermal Source Detection Using Satellite Data*  

## Architecture
1. **Group 1 (`backend/group1_thermal_intelligence`)**: Satellite thermal hotspot clustering, FRP & thermal density (`MW/km²`), temporal persistence, baseline deviation, and severity scoring.
2. **Group 2 (`backend/group2_context_intelligence`)**: OSM Industrial facility proximity, WorldBank/VIIRS Nightfire flaring differentiation, land-use, weather (Open-Meteo/IMD), and wildfire context.
3. **Group 4 (`backend/group4_evidence_intelligence`)**: Multi-spectral satellite evidence (`NDVI`, `NDBI`, `NBR`, `dNBR`, smoke plume & temporal confirmation).
4. **Group 3 (`backend/group3_classification`)**: Trained ML Ensemble (`RandomForest + HistGradientBoosting`), `RandomForestRegressor` for thermal density, `IsolationForest` anomaly detector, and Explainable AI (XAI) feature attributions.
5. **Emergency Geofencing & Offline PWA (`backend/geofencing` + `frontend/`)**:
   - **≤ 100m Critical Zone**: Automatically dispatches an emergency call from the closest user's phone number to the nearest **Fire Station** and **Police Station**, and renders an **offline-capable evacuation map** to the nearest safe zone.
   - **≤ 500m Warning Zone**: No phone call triggered; sends fire location, density, fire type, and offline-capable safest evacuation route.
   - **Zero-Open Background & Offline Resilience**: One-time consent registers the Service Worker (`sw.js`) and caches POIs, safe zones, and active alerts in IndexedDB/CacheStorage for offline use.

## Quick Start

### 1. Train ML Models
```bash
py scripts/train_models.py
```

### 2. Start Backend (FastAPI)
```bash
py -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Start Frontend (Next.js + Leaflet PWA)
```bash
cd frontend
npm install
npm run dev
```

### 4. Run End-to-End Tests
```bash
py -m pytest tests/test_gtis_end_to_end.py -v
```
