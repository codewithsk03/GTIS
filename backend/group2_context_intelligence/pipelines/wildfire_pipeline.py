"""
Wildfire Context Pipeline.

Orchestrates wildfire and natural-fire context feature engineering.

Flow:

Event Data
    ↓
Wildfire Context Features
    ↓
Natural Fire / Agricultural Burning Evidence
    ↓
Wildfire Feature Matrix
    ↓
Group 2 Pipeline
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..feature_engineering.wildfire_features import (
    build_wildfire_features,
)


@dataclass
class WildfirePipelineResult:
    """Metadata from the latest wildfire pipeline execution."""

    features: pd.DataFrame
    rows: int
    unique_events: int


class WildfirePipeline:
    """
    Wildfire/natural-fire context orchestration pipeline.

    Wildfire-specific calculations remain inside the dedicated
    wildfire context and feature-engineering modules. This
    pipeline handles validation, execution and result tracking.
    """

    def __init__(self) -> None:
        self.last_result: Optional[WildfirePipelineResult] = None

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
        Execute the wildfire context pipeline.

        Parameters
        ----------
        events:
            Event-level data containing event_id and available
            wildfire/natural-fire context information.

        Returns
        -------
        pandas.DataFrame
            Wildfire context feature matrix.
        """

        self._validate_events(events)

        features = build_wildfire_features(
            events
        )

        if not isinstance(features, pd.DataFrame):
            raise TypeError(
                "build_wildfire_features() must return "
                "a pandas DataFrame"
            )

        if "event_id" not in features.columns:
            raise ValueError(
                "Wildfire feature output must contain 'event_id'"
            )

        if features["event_id"].duplicated().any():
            raise ValueError(
                "Wildfire feature output must contain "
                "one row per event"
            )

        self.last_result = WildfirePipelineResult(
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


def run_wildfire_pipeline(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Convenience function for running the wildfire pipeline."""

    pipeline = WildfirePipeline()

    return pipeline.run(
        events=events
    )


__all__ = [
    "WildfirePipeline",
    "WildfirePipelineResult",
    "run_wildfire_pipeline",
]