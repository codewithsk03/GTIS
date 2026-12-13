export interface ExplainItem {
  feature: string;
  value: string;
  impact: string;
  summary: string;
}

export interface FireEvent {
  event_id: string;
  location_name: string;
  latitude: number;
  longitude: number;
  timestamp: string;
  fire_type: string;
  fire_type_label: string;
  confidence: number;
  class_probabilities: Record<string, number>;
  mean_frp: number;
  max_frp: number;
  thermal_density_mw_km2: number;
  predicted_density_mw_km2: number;
  density_category: string;
  anomaly_score: number;
  persistence_score: number;
  risk_score: number;
  risk_level: string;
  weather: {
    temperature_c: number;
    relative_humidity: number;
    wind_speed_mps: number;
    fire_weather_score: number;
    wind_direction_deg?: number;
  };
  spectral: {
    ndvi: number;
    ndbi: number;
    dnbr: number;
    smoke_plume_score: number;
  };
  explainability: ExplainItem[];
}

export interface FacilityPOI {
  id: string;
  name: string;
  type?: string;
  lat: number;
  lon: number;
  phone?: string;
  city?: string;
  hazard_level?: string;
  capacity?: number;
  distance_m?: number;
  distance_km?: number;
}

export interface EvacuationPlan {
  target: FacilityPOI;
  bearing_deg: number;
  direction_cardinal: string;
  waypoints: Array<{ lat: number; lon: number; label: string }>;
}

export interface DispatchRecord {
  dispatch_id: string;
  timestamp: string;
  event_id: string;
  fire_location: string;
  fire_type: string;
  thermal_density_mw_km2: number;
  closest_user_id: string;
  closest_user_name: string;
  caller_phone: string;
  distance_to_fire_m: number;
  call_triggered: boolean;
  targets_called: Array<{
    agency: string;
    name: string;
    phone: string;
    distance_km: number;
    status: string;
  }>;
  evacuation: EvacuationPlan;
}
