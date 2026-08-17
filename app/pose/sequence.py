from collections import deque
from typing import Optional

import numpy as np


class PoseSequenceBuffer:
    """
    Maintains a rolling history of normalized poses
    for one tracked person.
    """

    def __init__(self, max_length: int = 30):
        if max_length < 1:
            raise ValueError("max_length must be at least 1")

        self.max_length = max_length
        self._poses = deque(maxlen=max_length)

    def add(self, pose: np.ndarray) -> None:
        """Add one pose to the rolling sequence."""

        pose = np.asarray(pose, dtype=float)

        if pose.shape != (17, 2):
            raise ValueError(
                "Pose must have shape (17, 2)"
            )

        self._poses.append(pose.copy())

    def clear(self) -> None:
        """Remove all stored poses."""

        self._poses.clear()

    @property
    def length(self) -> int:
        """Number of poses currently stored."""

        return len(self._poses)

    @property
    def is_ready(self) -> bool:
        """Whether the buffer contains a complete sequence."""

        return len(self._poses) >= self.max_length

    def get(self) -> np.ndarray:
        """
        Return the stored pose sequence.

        Shape:
            (sequence_length, 17, 2)
        """

        if not self._poses:
            return np.empty((0, 17, 2), dtype=float)

        return np.stack(self._poses)