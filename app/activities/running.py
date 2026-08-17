import numpy as np


def _movement_amount(
    sequence: np.ndarray,
    keypoint_index: int,
) -> float:
    """
    Calculate average frame-to-frame movement
    for a keypoint.
    """

    points = sequence[:, keypoint_index, :]

    valid = np.all(np.isfinite(points), axis=1)

    points = points[valid]

    if len(points) < 2:
        return 0.0

    differences = np.diff(points, axis=0)

    distances = np.linalg.norm(
        differences,
        axis=1,
    )

    return float(np.mean(distances))


def detect_running(sequence: np.ndarray) -> float:
    """
    Estimate whether a pose sequence represents running.

    Uses ankle and knee movement.

    Returns:
        Confidence between 0.0 and 1.0.
    """

    if sequence.ndim != 3:
        return 0.0

    if sequence.shape[1:] != (17, 2):
        return 0.0

    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16
    LEFT_KNEE = 13
    RIGHT_KNEE = 14

    left_ankle = _movement_amount(
        sequence,
        LEFT_ANKLE,
    )

    right_ankle = _movement_amount(
        sequence,
        RIGHT_ANKLE,
    )

    left_knee = _movement_amount(
        sequence,
        LEFT_KNEE,
    )

    right_knee = _movement_amount(
        sequence,
        RIGHT_KNEE,
    )

    ankle_movement = (
        left_ankle + right_ankle
    ) / 2.0

    knee_movement = (
        left_knee + right_knee
    ) / 2.0

    movement = (
        ankle_movement * 0.6
        + knee_movement * 0.4
    )

    # Initial baseline thresholds.
    if movement >= 0.060:
        return 1.0

    if movement >= 0.045:
        return 0.8

    if movement >= 0.030:
        return 0.5

    return 0.0