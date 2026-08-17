import numpy as np


def _movement_amount(sequence: np.ndarray, keypoint_index: int) -> float:
    """
    Calculate total normalized movement of one keypoint
    across a pose sequence.
    """

    points = sequence[:, keypoint_index, :]

    valid = np.all(np.isfinite(points), axis=1)

    points = points[valid]

    if len(points) < 2:
        return 0.0

    differences = np.diff(points, axis=0)

    distances = np.linalg.norm(differences, axis=1)

    return float(np.mean(distances))


def detect_walking(sequence: np.ndarray) -> float:
    """
    Estimate whether the pose sequence represents walking.

    Uses ankle movement across time.

    Returns:
        Confidence between 0.0 and 1.0.
    """

    if sequence.ndim != 3:
        return 0.0

    if sequence.shape[1:] != (17, 2):
        return 0.0

    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16

    left_movement = _movement_amount(
        sequence,
        LEFT_ANKLE,
    )

    right_movement = _movement_amount(
        sequence,
        RIGHT_ANKLE,
    )

    average_movement = (
        left_movement + right_movement
    ) / 2.0

    # Initial heuristic threshold.
    # We will tune this using real videos later.
    if average_movement >= 0.035:
        return 1.0

    if average_movement >= 0.020:
        return 0.7

    if average_movement >= 0.010:
        return 0.4

    return 0.0