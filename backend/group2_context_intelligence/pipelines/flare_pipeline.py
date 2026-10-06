"""
Flare Intelligence Pipeline.

Orchestrates the flare-context feature engineering stage.

Flow:

Event Data
    ↓
Flare Feature Builder
    ↓
Flare Context Feature Matrix
    ↓
Group 2 Pipeline
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..feature_engineering.flare_feature import (
    build_flare_features,
)


@dataclass
class FlarePipelineResult:
    """Metadata from the latest flare pipeline execution."""

    features: pd.DataFrame
    rows: int
    unique_events: int


class FlarePipeline:
    """
    Flare intelligence orchestration pipeline.

    The actual flare intelligence logic is implemented in the
    dedicated flare modules and feature builder. This pipeline
    validates the event-level input, invokes the feature builder,
    validates the output and stores execution metadata.
    """

    def __init__(self) -> None:
        self.last_result: Optional[FlarePipelineResult] = None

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
        Execute the flare intelligence pipeline.

        Parameters
        ----------
        events:
            Event-level input containing event_id and available
            flare-context fields.

        Returns
        -------
        pandas.DataFrame
            Event-level flare feature matrix.
        """

        self._validate_events(events)

        features = build_flare_features(
            events
        )

        if not isinstance(features, pd.DataFrame):
            raise TypeError(
                "build_flare_features() must return "
                "a pandas DataFrame"
            )

        if "event_id" not in features.columns:
            raise ValueError(
                "Flare feature output must contain 'event_id'"
            )

        if features["event_id"].duplicated().any():
            raise ValueError(
                "Flare feature output must contain "
                "one row per event"
            )

        self.last_result = FlarePipelineResult(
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


def run_flare_pipeline(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Convenience function for running the flare pipeline."""

    pipeline = FlarePipeline()

    return pipeline.run(
        events=events
    )


__all__ = [
    "FlarePipeline",
    "FlarePipelineResult",
    "run_flare_pipeline",
]