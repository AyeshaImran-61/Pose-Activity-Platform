import numpy as np


def detect_sitting(pose: np.ndarray) -> float:
    """
    Estimate whether a normalized pose represents sitting.

    Returns:
        Confidence between 0.0 and 1.0.
    """

    if pose.shape != (17, 2):
        return 0.0

    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14

    required = [
        LEFT_HIP,
        RIGHT_HIP,
        LEFT_KNEE,
        RIGHT_KNEE,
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

    # Sitting tends to place the knees closer to
    # the hip vertically than an extended standing pose.
    vertical_distance = abs(knee_y - hip_y)

    if vertical_distance < 0.5:
        return 1.0

    if vertical_distance < 0.8:
        return 0.6

    return 0.0