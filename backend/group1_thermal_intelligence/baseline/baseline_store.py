from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd


BASELINE_TYPES = {
    "location": "location_baseline.pkl",
    "temporal": "temporal_baseline.pkl",
    "seasonal": "seasonal_baseline.pkl",
    "facility": "facility_baseline.pkl",
}


class BaselineStore:
    """
    Centralized storage/access layer for Group 1 baseline outputs.

    The store loads already-generated baseline checkpoints.
    It does not calculate baselines itself.
    """

    def __init__(
        self,
        baseline_directory: str | Path,
    ) -> None:

        self.baseline_directory = Path(
            baseline_directory
        )

        if not self.baseline_directory.exists():
            raise FileNotFoundError(
                "Baseline directory does not exist: "
                f"{self.baseline_directory}"
            )

        self._cache: Dict[
            str,
            pd.DataFrame,
        ] = {}

    # ---------------------------------------------------------
    # Path handling
    # ---------------------------------------------------------

    def get_path(
        self,
        baseline_type: str,
    ) -> Path:

        baseline_type = (
            baseline_type
            .strip()
            .lower()
        )

        if baseline_type not in BASELINE_TYPES:
            raise ValueError(
                f"Unknown baseline type: "
                f"{baseline_type}. "
                f"Supported: "
                f"{list(BASELINE_TYPES.keys())}"
            )

        return (
            self.baseline_directory
            / BASELINE_TYPES[baseline_type]
        )

    # ---------------------------------------------------------
    # Availability
    # ---------------------------------------------------------

    def exists(
        self,
        baseline_type: str,
    ) -> bool:

        return self.get_path(
            baseline_type
        ).exists()

    # ---------------------------------------------------------
    # Load
    # ---------------------------------------------------------

    def load(
        self,
        baseline_type: str,
        use_cache: bool = True,
    ) -> pd.DataFrame:

        baseline_type = (
            baseline_type
            .strip()
            .lower()
        )

        if (
            use_cache
            and baseline_type in self._cache
        ):
            return self._cache[
                baseline_type
            ]

        path = self.get_path(
            baseline_type
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found for "
                f"'{baseline_type}': {path}"
            )

        dataframe = pd.read_pickle(
            path
        )

        if not isinstance(
            dataframe,
            pd.DataFrame,
        ):
            raise TypeError(
                f"Checkpoint '{path}' "
                "does not contain a DataFrame."
            )

        if use_cache:
            self._cache[
                baseline_type
            ] = dataframe

        return dataframe

    # ---------------------------------------------------------
    # Optional load
    # ---------------------------------------------------------

    def load_if_exists(
        self,
        baseline_type: str,
        use_cache: bool = True,
    ) -> Optional[pd.DataFrame]:

        if not self.exists(
            baseline_type
        ):
            return None

        return self.load(
            baseline_type,
            use_cache=use_cache,
        )

    # ---------------------------------------------------------
    # Cache
    # ---------------------------------------------------------

    def clear_cache(
        self,
        baseline_type: Optional[str] = None,
    ) -> None:

        if baseline_type is None:
            self._cache.clear()
            return

        baseline_type = (
            baseline_type
            .strip()
            .lower()
        )

        self._cache.pop(
            baseline_type,
            None,
        )

    # ---------------------------------------------------------
    # Store a baseline
    # ---------------------------------------------------------

    def save(
        self,
        baseline_type: str,
        dataframe: pd.DataFrame,
    ) -> Path:

        if not isinstance(
            dataframe,
            pd.DataFrame,
        ):
            raise TypeError(
                "dataframe must be a pandas DataFrame."
            )

        path = self.get_path(
            baseline_type
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        dataframe.to_pickle(
            path,
            protocol=5,
        )

        self._cache[
            baseline_type.strip().lower()
        ] = dataframe

        return path

    # ---------------------------------------------------------
    # Inventory
    # ---------------------------------------------------------

    def inventory(self) -> pd.DataFrame:

        rows = []

        for baseline_type, filename in (
            BASELINE_TYPES.items()
        ):

            path = (
                self.baseline_directory
                / filename
            )

            rows.append(
                {
                    "baseline_type":
                        baseline_type,
                    "filename":
                        filename,
                    "exists":
                        path.exists(),
                    "size_mb":
                        (
                            path.stat().st_size
                            / (1024 ** 2)
                        )
                        if path.exists()
                        else 0.0,
                }
            )

        return pd.DataFrame(
            rows
        )

    # ---------------------------------------------------------
    # Load multiple baselines
    # ---------------------------------------------------------

    def load_multiple(
        self,
        baseline_types: list[str],
        use_cache: bool = True,
    ) -> Dict[
        str,
        pd.DataFrame,
    ]:

        result = {}

        for baseline_type in baseline_types:

            result[
                baseline_type.strip().lower()
            ] = self.load(
                baseline_type,
                use_cache=use_cache,
            )

        return result


def create_baseline_store(
    project_root: str | Path,
) -> BaselineStore:

    project_root = Path(
        project_root
    )

    baseline_directory = (
        project_root
        / "backend"
        / "group1_thermal_intelligence"
        / "data"
        / "baselines"
    )

    return BaselineStore(
        baseline_directory
    )