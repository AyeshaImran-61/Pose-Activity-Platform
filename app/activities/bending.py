import numpy as np


def _angle_from_vertical(
    shoulder_center: np.ndarray,
    hip_center: np.ndarray,
) -> float | None:
    """
    Calculate torso tilt from the vertical axis.

    Returns:
        Angle in degrees.
    """

    vector = shoulder_center - hip_center

    if not np.all(np.isfinite(vector)):
        return None

    magnitude = np.linalg.norm(vector)

    if magnitude <= 1e-6:
        return None

    # Vertical reference vector.
    vertical = np.array([0.0, -1.0])

    cosine = np.dot(vector, vertical) / magnitude

    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine))

    return float(angle)


def detect_bending(pose: np.ndarray) -> float:
    """
    Estimate whether the person is bending.

    Returns:
        Confidence between 0.0 and 1.0.
    """

    if pose.shape != (17, 2):
        return 0.0

    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_HIP = 11
    RIGHT_HIP = 12

    required = [
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_HIP,
        RIGHT_HIP,
    ]

    for index in required:
        if not np.all(np.isfinite(pose[index])):
            return 0.0

    shoulder_center = (
        pose[LEFT_SHOULDER] +
        pose[RIGHT_SHOULDER]
    ) / 2.0

    hip_center = (
        pose[LEFT_HIP] +
        pose[RIGHT_HIP]
    ) / 2.0

    torso_angle = _angle_from_vertical(
        shoulder_center,
        hip_center,
    )

    if torso_angle is None:
        return 0.0

    # Initial heuristic thresholds.
    if torso_angle >= 45.0:
        return 1.0

    if torso_angle >= 30.0:
        return 0.7

    if torso_angle >= 20.0:
        return 0.4

    return 0.0