"""
Group 3 AI/ML Classification, Thermal Density, Anomaly & Explainability Engine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from backend.data_pipeline.firms_loader import FEATURE_COLUMNS


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

HUMAN_LABELS = {
    "industrial_fire": "Industrial Fire (Accidental / Hazard)",
    "persistent_thermal_source": "Persistent Thermal Source (Flare / Furnace)",
    "vegetation_fire": "Vegetation / Forest Fire",
    "agricultural_burning": "Agricultural / Crop Burning",
}


class Group3ThermalClassifier:
    """Loads trained Group 3 ML artifacts and performs explainable inference."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.classifier = joblib.load(models_dir / "fire_classifier.joblib")
        self.density_regressor = joblib.load(models_dir / "density_regressor.joblib")
        self.anomaly_detector = joblib.load(models_dir / "anomaly_detector.joblib")
        self.label_encoder = joblib.load(models_dir / "label_encoder.joblib")
        metrics_path = models_dir / "model_metrics.json"
        self.metrics: Dict[str, Any] = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.exists()
            else {}
        )

    def predict_events(self, events_df: pd.DataFrame) -> List[Dict[str, Any]]:
        if events_df is None or events_df.empty:
            return []

        df = events_df.copy()
        for col in FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = 0.0

        X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0.0)

        probs = self.classifier.predict_proba(X)
        pred_indices = np.argmax(probs, axis=1)
        pred_classes = self.label_encoder.inverse_transform(pred_indices)
        pred_density = np.clip(self.density_regressor.predict(X), 1.0, None)
        # IsolationForest decision_function: negative = more anomalous
        raw_anom = -self.anomaly_detector.decision_function(X)
        anom_scores = np.clip((raw_anom + 0.25) / 0.55, 0.0, 1.0)

        results: List[Dict[str, Any]] = []
        for idx, row in df.iterrows():
            i = df.index.get_loc(idx)
            fire_type = str(pred_classes[i])
            class_probs = {
                str(cls): round(float(probs[i, c_idx]), 4)
                for c_idx, cls in enumerate(self.label_encoder.classes_)
            }
            confidence = float(np.max(probs[i]))
            density = float(row.get("thermal_density_mw_km2", pred_density[i]))
            anom = float(anom_scores[i])

            # Composite Risk Score (0-100)
            type_weight = {
                "industrial_fire": 1.0,
                "vegetation_fire": 0.85,
                "agricultural_burning": 0.45,
                "persistent_thermal_source": 0.20,
            }.get(fire_type, 0.5)

            risk_raw = (
                35.0 * type_weight
                + 25.0 * min(1.0, density / 250.0)
                + 20.0 * anom
                + 20.0 * float(row.get("severity_score", 0.5))
            )
            risk_score = round(float(np.clip(risk_raw, 5.0, 99.5)), 1)

            if risk_score >= 78:
                risk_level = "CRITICAL"
            elif risk_score >= 58:
                risk_level = "HIGH"
            elif risk_score >= 35:
                risk_level = "MODERATE"
            else:
                risk_level = "LOW"

            if density >= 200:
                density_cat = "Extreme"
            elif density >= 100:
                density_cat = "High"
            elif density >= 40:
                density_cat = "Moderate"
            else:
                density_cat = "Low"

            reasons = self._explain_event(row, fire_type)

            results.append(
                {
                    "event_id": str(row.get("event_id", f"EVT-{i+1}")),
                    "location_name": str(row.get("location_name", "Detected Thermal Zone")),
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "timestamp": str(row.get("timestamp", "")),
                    "fire_type": fire_type,
                    "fire_type_label": HUMAN_LABELS.get(fire_type, fire_type),
                    "confidence": round(confidence, 4),
                    "class_probabilities": class_probs,
                    "mean_frp": round(float(row.get("mean_frp", 0.0)), 2),
                    "max_frp": round(float(row.get("max_frp", 0.0)), 2),
                    "thermal_density_mw_km2": round(density, 2),
                    "predicted_density_mw_km2": round(float(pred_density[i]), 2),
                    "density_category": density_cat,
                    "anomaly_score": round(anom, 3),
                    "persistence_score": round(float(row.get("persistence_score", 0.0)), 3),
                    "risk_score": risk_score,
                    "risk_level": risk_level,
                    "weather": {
                        "temperature_c": round(float(row.get("temperature_c", 32.0)), 1),
                        "relative_humidity": round(float(row.get("relative_humidity", 42.0)), 1),
                        "wind_speed_mps": round(float(row.get("wind_speed_mps", 4.5)), 1),
                        "fire_weather_score": round(float(row.get("fire_weather_score", 0.5)), 2),
                    },
                    "spectral": {
                        "ndvi": round(float(row.get("ndvi", 0.0)), 3),
                        "ndbi": round(float(row.get("ndbi", 0.0)), 3),
                        "dnbr": round(float(row.get("dnbr", 0.0)), 3),
                        "smoke_plume_score": round(float(row.get("smoke_plume_score", 0.0)), 2),
                    },
                    "explainability": reasons,
                }
            )
        return results

    @staticmethod
    def _explain_event(row: pd.Series, fire_type: str) -> List[Dict[str, Any]]:
        reasons: List[Dict[str, Any]] = []
        fac_dist = float(row.get("facility_distance_km", 10.0))
        pers = float(row.get("persistence_score", 0.0))
        frp_z = float(row.get("frp_deviation_z", 0.0))
        dnbr = float(row.get("dnbr", 0.0))
        ndvi = float(row.get("ndvi", 0.0))
        ag_prob = float(row.get("agricultural_burning_probability", 0.0))

        if fac_dist < 2.0:
            reasons.append({
                "feature": "facility_distance_km",
                "value": f"{fac_dist:.2f} km",
                "impact": "+0.34",
                "summary": f"Located {fac_dist:.2f} km from mapped OSM industrial facility.",
            })
        if frp_z > 2.0:
            reasons.append({
                "feature": "frp_deviation_z",
                "value": f"+{frp_z:.1f}σ",
                "impact": "+0.28",
                "summary": f"Thermal radiative power spiked +{frp_z:.1f}σ above historical baseline.",
            })
        if pers > 0.65:
            reasons.append({
                "feature": "persistence_score",
                "value": f"{pers:.2f}",
                "impact": "+0.39" if fire_type == "persistent_thermal_source" else "-0.15",
                "summary": f"High multi-week recurrence ({pers:.0%}) matches routine flare/furnace behavior.",
            })
        elif pers < 0.25:
            reasons.append({
                "feature": "persistence_score",
                "value": f"{pers:.2f}",
                "impact": "+0.22",
                "summary": "Transient thermal signature (not a recurring flare/stack).",
            })
        if dnbr > 0.30:
            reasons.append({
                "feature": "dnbr",
                "value": f"{dnbr:.2f}",
                "impact": "+0.21",
                "summary": f"Sentinel-2 dNBR burn severity ({dnbr:.2f}) confirms active combustion.",
            })
        if ndvi > 0.40:
            reasons.append({
                "feature": "ndvi",
                "value": f"{ndvi:.2f}",
                "impact": "+0.26",
                "summary": f"High pre-fire vegetation index (NDVI {ndvi:.2f}) indicates biomass/forest fuel.",
            })
        if ag_prob > 0.60:
            reasons.append({
                "feature": "agricultural_burning_probability",
                "value": f"{ag_prob:.0%}",
                "impact": "+0.31",
                "summary": "Cropland land-cover & seasonal stubble-burning pattern detected.",
            })
        return reasons[:4]
