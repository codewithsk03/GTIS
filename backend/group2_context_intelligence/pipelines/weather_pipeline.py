"""
Weather Context Pipeline.

Orchestrates weather-context feature engineering for thermal events.

Flow:

Event Data
    ↓
Weather Feature Builder
    ↓
Weather Context Feature Matrix
    ↓
Group 2 Pipeline
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..feature_engineering.weather_features import (
    build_weather_features,
)


@dataclass
class WeatherPipelineResult:
    """Metadata from the latest weather pipeline execution."""

    features: pd.DataFrame
    rows: int
    unique_events: int


class WeatherPipeline:
    """
    Weather context orchestration pipeline.

    Weather-specific calculations remain inside the weather
    context and feature-engineering modules. This pipeline
    handles validation, execution and result tracking.
    """

    def __init__(self) -> None:
        self.last_result: Optional[WeatherPipelineResult] = None

    # ================================================================
    # VALIDATION
    # ================================================================

    @staticmethod
    def _validate_events(
        events: pd.DataFrame,
    ) -> None:
        """Validate event-level input."""

        if not isinstance(events, pd.DataFrame):
            raise TypeError(
                "events must be a pandas DataFrame"
            )

        if "event_id" not in events.columns:
            raise ValueError(
                "events must contain 'event_id'"
            )

        if events["event_id"].duplicated().any():
            raise ValueError(
                "events must contain unique event_id values"
            )

    # ================================================================
    # EXECUTION
    # ================================================================

    def run(
        self,
        events: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Execute the weather context pipeline.

        Parameters
        ----------
        events:
            Event-level data containing event_id and available
            weather-context information.

        Returns
        -------
        pandas.DataFrame
            Weather feature matrix.
        """

        self._validate_events(events)

        features = build_weather_features(
            events
        )

        if not isinstance(features, pd.DataFrame):
            raise TypeError(
                "build_weather_features() must return "
                "a pandas DataFrame"
            )

        if "event_id" not in features.columns:
            raise ValueError(
                "Weather feature output must contain 'event_id'"
            )

        if features["event_id"].duplicated().any():
            raise ValueError(
                "Weather feature output must contain "
                "one row per event"
            )

        self.last_result = WeatherPipelineResult(
            features=features,
            rows=int(len(features)),
            unique_events=int(
                features["event_id"].nunique()
            ),
        )

        return features

    # ================================================================
    # SUMMARY
    # ================================================================

    def summary(self) -> dict:
        """Return information about the latest execution."""

        if self.last_result is None:
            return {
                "status": "not_run",
                "rows": 0,
                "unique_events": 0,
            }

        return {
            "status": "completed",
            "rows": self.last_result.rows,
            "unique_events": self.last_result.unique_events,
        }


def run_weather_pipeline(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Convenience function for running the weather pipeline."""

    pipeline = WeatherPipeline()

    return pipeline.run(
        events=events
    )


__all__ = [
    "WeatherPipeline",
    "WeatherPipelineResult",
    "run_weather_pipeline",
]