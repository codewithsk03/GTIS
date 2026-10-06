"""
Industrial Context Pipeline.

Orchestrates the industrial-context feature engineering stage.

Flow:

Event Data
    ↓
Industrial Feature Builder
    ↓
Industrial Context Feature Matrix
    ↓
Group 2 Pipeline
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..feature_engineering.industrial_features import (
    build_industrial_features,
)


@dataclass
class IndustrialPipelineResult:
    """Metadata from the latest industrial pipeline run."""

    features: pd.DataFrame
    rows: int
    unique_events: int


class IndustrialPipeline:
    """
    Industrial context orchestration pipeline.

    The individual industrial intelligence modules are implemented
    separately. This pipeline is responsible only for validating
    input data, invoking the industrial feature builder and
    returning the event-level industrial feature matrix.
    """

    def __init__(self) -> None:
        self.last_result: Optional[IndustrialPipelineResult] = None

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
        Execute the industrial context pipeline.

        Parameters
        ----------
        events:
            Event-level input containing event_id and any
            industrial-context fields required by the
            existing industrial feature builder.

        Returns
        -------
        pandas.DataFrame
            Industrial context feature matrix.
        """

        self._validate_events(events)

        features = build_industrial_features(
            events
        )

        if not isinstance(features, pd.DataFrame):
            raise TypeError(
                "build_industrial_features() must return "
                "a pandas DataFrame"
            )

        if "event_id" not in features.columns:
            raise ValueError(
                "Industrial feature output must contain 'event_id'"
            )

        if features["event_id"].duplicated().any():
            raise ValueError(
                "Industrial feature output must contain "
                "one row per event"
            )

        self.last_result = IndustrialPipelineResult(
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


def run_industrial_pipeline(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convenience function for running the industrial pipeline.
    """

    pipeline = IndustrialPipeline()

    return pipeline.run(
        events=events
    )


__all__ = [
    "IndustrialPipeline",
    "IndustrialPipelineResult",
    "run_industrial_pipeline",
]