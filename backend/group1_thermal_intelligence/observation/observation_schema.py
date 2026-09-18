from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class ThermalObservation:
    """
    Standard representation of one FIRMS thermal observation.
    """

    observation_id: str

    timestamp: datetime

    latitude: float
    longitude: float

    satellite: str
    instrument: str
    sensor_family: str
    sensor_name: str

    brightness: Optional[float] = None
    bright_t31: Optional[float] = None
    frp: Optional[float] = None

    confidence_original: Optional[str] = None
    confidence_score: Optional[float] = None

    daynight: Optional[str] = None
    thermal_type: Optional[str] = None

    scan: Optional[float] = None
    track: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "observation_id": self.observation_id,
            "timestamp": self.timestamp,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "satellite": self.satellite,
            "instrument": self.instrument,
            "sensor_family": self.sensor_family,
            "sensor_name": self.sensor_name,
            "brightness": self.brightness,
            "bright_t31": self.bright_t31,
            "frp": self.frp,
            "confidence_original": self.confidence_original,
            "confidence_score": self.confidence_score,
            "daynight": self.daynight,
            "thermal_type": self.thermal_type,
            "scan": self.scan,
            "track": self.track,
        }