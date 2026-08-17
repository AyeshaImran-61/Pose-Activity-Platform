import numpy as np


def _is_valid(pose: np.ndarray, index: int) -> bool:
    """Check whether a keypoint contains valid coordinates."""

    return np.all(np.isfinite(pose[index]))


def detect_hand_raised(pose: np.ndarray) -> float:
    """
    Detect whether either hand is raised above its shoulder.

    Returns:
        Confidence between 0.0 and 1.0.
    """

    if pose.shape != (17, 2):
        return 0.0

    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_WRIST = 9
    RIGHT_WRIST = 10

    left_valid = (
        _is_valid(pose, LEFT_SHOULDER)
        and _is_valid(pose, LEFT_WRIST)
    )

    right_valid = (
        _is_valid(pose, RIGHT_SHOULDER)
        and _is_valid(pose, RIGHT_WRIST)
    )

    left_raised = False
    right_raised = False

    if left_valid:
        left_raised = (
            pose[LEFT_WRIST, 1]
            < pose[LEFT_SHOULDER, 1]
        )

    if right_valid:
        right_raised = (
            pose[RIGHT_WRIST, 1]
            < pose[RIGHT_SHOULDER, 1]
        )

    if left_raised and right_raised:
        return 1.0

    if left_raised or right_raised:
        return 0.9

    return 0.0