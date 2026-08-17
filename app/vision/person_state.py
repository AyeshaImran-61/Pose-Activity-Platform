from dataclasses import dataclass, field

import numpy as np

from app.activities.activity_smoother import ActivitySmoother
from app.pose.sequence import PoseSequenceBuffer


@dataclass
class PersonState:
    """
    Stores all temporal state belonging to one tracked person.
    """

    track_id: int
    sequence_length: int = 30

    pose_history: PoseSequenceBuffer = field(init=False)
    activity_smoother: ActivitySmoother = field(init=False)

    current_activity: str = "unknown"
    activity_confidence: float = 0.0

    total_frames: int = 0

    def __post_init__(self):

        self.pose_history = PoseSequenceBuffer(
            max_length=self.sequence_length
        )

        self.activity_smoother = ActivitySmoother(
            window_size=5,
            minimum_votes=3,
        )

    def add_pose(self, pose: np.ndarray) -> None:
        """
        Add one normalized pose to this person's history.
        """

        self.pose_history.add(pose)

        self.total_frames += 1

    @property
    def is_ready(self) -> bool:
        """
        Check whether enough frames exist for
        temporal activity recognition.
        """

        return self.pose_history.is_ready

    @property
    def sequence(self) -> np.ndarray:
        """
        Return the stored pose sequence.
        """

        return self.pose_history.get()

    def update_activity(
        self,
        activity: str,
        confidence: float,
    ) -> None:
        """
        Update raw activity through temporal smoothing.
        """

        result = self.activity_smoother.update(
            activity,
            confidence,
        )

        self.current_activity = result.name
        self.activity_confidence = result.confidence


class PersonStateManager:
    """
    Maintains independent state for every tracked person.
    """

    def __init__(
        self,
        sequence_length: int = 30,
    ):
        self.sequence_length = sequence_length

        self._people: dict[int, PersonState] = {}

    def get_or_create(
        self,
        track_id: int,
    ) -> PersonState:
        """
        Return existing person state or create a new one.
        """

        if track_id not in self._people:

            self._people[track_id] = PersonState(
                track_id=track_id,
                sequence_length=self.sequence_length,
            )

        return self._people[track_id]

    def get(
        self,
        track_id: int,
    ):
        """
        Return a person's state if it exists.
        """

        return self._people.get(track_id)

    def remove(
        self,
        track_id: int,
    ) -> None:
        """
        Remove a person's state.
        """

        self._people.pop(
            track_id,
            None,
        )

    @property
    def active_ids(self) -> list[int]:
        """
        Return all stored tracking IDs.
        """

        return list(
            self._people.keys()
        )

    def clear(self) -> None:
        """
        Clear all person states.
        """

        self._people.clear()