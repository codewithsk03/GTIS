"""
Group 2 Context Intelligence Pipeline.

Orchestrates the Group 2 context layers and prepares the
unified event-level feature matrix.

Group 1 Event
    ↓
Industrial Context
    ↓
Flare Context
    ↓
Land-use Context
    ↓
Weather Context
    ↓
Wildfire Context
    ↓
Unified Context Data
    ↓
Feature Builder
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..feature_engineering.feature_builder import build_feature_matrix


@dataclass
class Group2PipelineResult:
    """Metadata produced by the latest pipeline execution."""

    features: pd.DataFrame
    rows: int
    unique_events: int


class Group2Pipeline:
    """
    Main Group 2 orchestration pipeline.

    This class does not implement individual context algorithms.
    Those are handled by the dedicated Group 2 modules.
    """

    def __init__(self) -> None:
        self.last_result: Optional[Group2PipelineResult] = None

    @staticmethod
    def _validate_frame(
        frame: pd.DataFrame,
        name: str,
    ) -> None:
        """Validate an event-level DataFrame."""

        if not isinstance(frame, pd.DataFrame):
            raise TypeError(
                f"{name} must be a pandas DataFrame"
            )

        if "event_id" not in frame.columns:
            raise ValueError(
                f"{name} must contain 'event_id'"
            )

        if frame["event_id"].duplicated().any():
            raise ValueError(
                f"{name} must contain unique event_id values"
            )

    @staticmethod
    def _merge_context(
        base: pd.DataFrame,
        context: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Merge one context DataFrame into the event table.

        Base events are always preserved.
        """

        if context is None:
            return base

        context = context.copy()

        overlapping_columns = (
            set(base.columns)
            & set(context.columns)
        ) - {"event_id"}

        if overlapping_columns:
            context = context.drop(
                columns=list(overlapping_columns)
            )

        return base.merge(
            context,
            on="event_id",
            how="left",
            validate="one_to_one",
        )

    def run(
        self,
        events: pd.DataFrame,
        industrial_features: Optional[pd.DataFrame] = None,
        flare_features: Optional[pd.DataFrame] = None,
        landuse_features: Optional[pd.DataFrame] = None,
        weather_features: Optional[pd.DataFrame] = None,
        wildfire_features: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Execute the Group 2 pipeline.

        Parameters
        ----------
        events:
            Base Group 1 event table.

        industrial_features:
            Industrial context features.

        flare_features:
            Flare intelligence features.

        landuse_features:
            Land-use features.

        weather_features:
            Weather features.

        wildfire_features:
            Wildfire/natural-fire features.

        Returns
        -------
        pandas.DataFrame
            Final Group 2 feature matrix.
        """

        # ------------------------------------------------------------
        # Validate base events
        # ------------------------------------------------------------

        self._validate_frame(
            events,
            "events",
        )

        # ------------------------------------------------------------
        # Validate optional context tables
        # ------------------------------------------------------------

        optional_contexts = {
            "industrial_features": industrial_features,
            "flare_features": flare_features,
            "landuse_features": landuse_features,
            "weather_features": weather_features,
            "wildfire_features": wildfire_features,
        }

        for name, frame in optional_contexts.items():

            if frame is not None:
                self._validate_frame(
                    frame,
                    name,
                )

        # ------------------------------------------------------------
        # Start with Group 1 events
        # ------------------------------------------------------------

        unified_events = events.copy()

        # ------------------------------------------------------------
        # Merge Group 2 context layers
        # ------------------------------------------------------------

        unified_events = self._merge_context(
            unified_events,
            industrial_features,
        )

        unified_events = self._merge_context(
            unified_events,
            flare_features,
        )

        unified_events = self._merge_context(
            unified_events,
            landuse_features,
        )

        unified_events = self._merge_context(
            unified_events,
            weather_features,
        )

        unified_events = self._merge_context(
            unified_events,
            wildfire_features,
        )

        # ------------------------------------------------------------
        # Build final Group 2 feature matrix
        #
        # Existing feature_builder API:
        #
        # build_feature_matrix(
        #     events,
        #     include_event_id=True
        # )
        # ------------------------------------------------------------

        features = build_feature_matrix(
            unified_events,
            include_event_id=True,
        )

        # ------------------------------------------------------------
        # Store execution metadata
        # ------------------------------------------------------------

        self.last_result = Group2PipelineResult(
            features=features,
            rows=int(len(features)),
            unique_events=int(
                features["event_id"].nunique()
            ),
        )

        return features

    def summary(self) -> dict:
        """Return information about the latest pipeline run."""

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


def run_group2_pipeline(
    events: pd.DataFrame,
    industrial_features: Optional[pd.DataFrame] = None,
    flare_features: Optional[pd.DataFrame] = None,
    landuse_features: Optional[pd.DataFrame] = None,
    weather_features: Optional[pd.DataFrame] = None,
    wildfire_features: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Convenience function for executing Group 2.
    """

    pipeline = Group2Pipeline()

    return pipeline.run(
        events=events,
        industrial_features=industrial_features,
        flare_features=flare_features,
        landuse_features=landuse_features,
        weather_features=weather_features,
        wildfire_features=wildfire_features,
    )


__all__ = [
    "Group2Pipeline",
    "Group2PipelineResult",
    "run_group2_pipeline",
]