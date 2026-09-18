import pandas as pd
import h3


class UnionFind:
    """
    Efficient structure for linking related
    spatio-temporal candidates.
    """

    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[
                self.parent[value]
            ]
            value = self.parent[value]

        return value

    def union(
        self,
        first: int,
        second: int
    ) -> None:

        root_first = self.find(first)
        root_second = self.find(second)

        if root_first == root_second:
            return

        if self.rank[root_first] < self.rank[root_second]:
            self.parent[root_first] = root_second

        elif self.rank[root_first] > self.rank[root_second]:
            self.parent[root_second] = root_first

        else:
            self.parent[root_second] = root_first
            self.rank[root_first] += 1


def link_candidates_into_events(
    candidate_summary: pd.DataFrame,
    max_time_gap_minutes: int = 30,
    spatial_ring: int = 1
) -> pd.DataFrame:
    """
    Link spatio-temporal candidates into thermal events.

    Candidates are linked when:
    1. They occur in the same time window or within
       the allowed forward temporal gap.
    2. Their H3 cells are identical or spatially adjacent.

    Multiple candidates can exist in the same
    H3 cell and time window.

    Returns:
        Candidate-to-event mapping.
    """

    required_columns = [
        "candidate_id",
        "spatial_cell",
        "time_window",
    ]

    for column in required_columns:
        if column not in candidate_summary.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    if max_time_gap_minutes <= 0:
        raise ValueError(
            "max_time_gap_minutes must be greater than 0."
        )

    if spatial_ring < 0:
        raise ValueError(
            "spatial_ring cannot be negative."
        )

    candidates = candidate_summary.copy()

    candidates["time_window"] = pd.to_datetime(
        candidates["time_window"],
        errors="coerce"
    )

    if candidates["time_window"].isna().any():
        raise ValueError(
            "Invalid time_window values found."
        )

    candidates = candidates.reset_index(drop=True)

    candidate_count = len(candidates)

    if candidate_count == 0:
        raise ValueError(
            "No candidates available for event linking."
        )

    # --------------------------------------------------
    # Build one-to-many lookup
    #
    # (spatial_cell, time_window)
    #       ->
    # [candidate indexes]
    # --------------------------------------------------

    lookup = {}

    for index, row in enumerate(
        candidates.itertuples(index=False)
    ):

        key = (
            row.spatial_cell,
            row.time_window
        )

        lookup.setdefault(key, []).append(index)

    # --------------------------------------------------
    # Cache H3 neighborhoods
    # --------------------------------------------------

    unique_cells = (
        candidates["spatial_cell"]
        .dropna()
        .unique()
    )

    neighbor_cache = {
        cell: h3.grid_disk(
            cell,
            spatial_ring
        )
        for cell in unique_cells
    }

    union_find = UnionFind(candidate_count)

    # --------------------------------------------------
    # Current FIRMS candidate time resolution
    # --------------------------------------------------

    time_step_minutes = 30

    if max_time_gap_minutes < time_step_minutes:

        time_offsets = [0]

    else:

        number_of_steps = (
            max_time_gap_minutes
            // time_step_minutes
        )

        time_offsets = [
            step * time_step_minutes
            for step in range(
                number_of_steps + 1
            )
        ]

    # --------------------------------------------------
    # Link candidates
    # --------------------------------------------------

    for index, row in enumerate(
        candidates.itertuples(index=False)
    ):

        current_cell = row.spatial_cell
        current_time = row.time_window

        neighboring_cells = neighbor_cache[
            current_cell
        ]

        for offset_minutes in time_offsets:

            target_time = (
                current_time
                + pd.Timedelta(
                    minutes=offset_minutes
                )
            )

            for neighbor_cell in neighboring_cells:

                matching_indexes = lookup.get(
                    (
                        neighbor_cell,
                        target_time
                    ),
                    []
                )

                for neighbor_index in matching_indexes:

                    # ----------------------------------------------
                    # Same time window
                    #
                    # Process pair only once.
                    # ----------------------------------------------

                    if offset_minutes == 0:

                        if neighbor_index <= index:
                            continue

                    # ----------------------------------------------
                    # Future time window
                    # ----------------------------------------------

                    union_find.union(
                        index,
                        neighbor_index
                    )

    # --------------------------------------------------
    # Generate connected event IDs
    # --------------------------------------------------

    root_to_event = {}
    event_ids = []

    next_event_number = 0

    for index in range(candidate_count):

        root = union_find.find(index)

        if root not in root_to_event:

            root_to_event[root] = (
                f"EVENT_{next_event_number:08d}"
            )

            next_event_number += 1

        event_ids.append(
            root_to_event[root]
        )

    # --------------------------------------------------
    # Build result
    # --------------------------------------------------

    result = candidates.copy()

    result["event_id"] = event_ids

    return result