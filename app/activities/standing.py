import numpy as np


def detect_standing(pose: np.ndarray) -> float:
    """
    Estimate whether a normalized pose represents standing.

    Returns:
        Confidence between 0.0 and 1.0.
    """

    if pose.shape != (17, 2):
        return 0.0

    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16

    required = [
        LEFT_HIP,
        RIGHT_HIP,
        LEFT_KNEE,
        RIGHT_KNEE,
        LEFT_ANKLE,
        RIGHT_ANKLE,
    ]

    for index in required:
        if not np.all(np.isfinite(pose[index])):
            return 0.0

    hip_y = (
        pose[LEFT_HIP, 1] +
        pose[RIGHT_HIP, 1]
    ) / 2

    knee_y = (
        pose[LEFT_KNEE, 1] +
        pose[RIGHT_KNEE, 1]
    ) / 2

    ankle_y = (
        pose[LEFT_ANKLE, 1] +
        pose[RIGHT_ANKLE, 1]
    ) / 2

    # In normalized image coordinates, lower body points
    # generally have larger Y values.
    hip_to_knee = knee_y - hip_y
    knee_to_ankle = ankle_y - knee_y

    if hip_to_knee <= 0 or knee_to_ankle <= 0:
        return 0.0

    # Standing generally produces a relatively extended
    # vertical lower body.
    ratio = hip_to_knee / knee_to_ankle

    if 0.5 <= ratio <= 2.0:
        return 1.0

    if 0.3 <= ratio <= 2.5:
        return 0.6

    return 0.0