from typing import Optional

import numpy as np


def calculate_angle(
    point_a: Optional[np.ndarray],
    point_b: Optional[np.ndarray],
    point_c: Optional[np.ndarray],
) -> Optional[float]:
    """
    Calculate the angle ABC in degrees.

    point_b is the vertex of the angle.

    Returns None if any required point is missing or invalid.
    """

    if point_a is None or point_b is None or point_c is None:
        return None

    try:
        a = np.asarray(point_a, dtype=float)
        b = np.asarray(point_b, dtype=float)
        c = np.asarray(point_c, dtype=float)

        if a.shape != (2,) or b.shape != (2,) or c.shape != (2,):
            return None

        if not (
            np.all(np.isfinite(a))
            and np.all(np.isfinite(b))
            and np.all(np.isfinite(c))
        ):
            return None

        vector_ba = a - b
        vector_bc = c - b

        magnitude_ba = np.linalg.norm(vector_ba)
        magnitude_bc = np.linalg.norm(vector_bc)

        if magnitude_ba == 0 or magnitude_bc == 0:
            return None

        cosine_angle = np.dot(vector_ba, vector_bc) / (
            magnitude_ba * magnitude_bc
        )

        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

        angle = np.degrees(np.arccos(cosine_angle))

        return float(angle)

    except (TypeError, ValueError):
        return None
def left_elbow_angle(keypoints) -> Optional[float]:
    """Calculate the left elbow angle."""
    return calculate_angle(
        keypoints.left_shoulder,
        keypoints.left_elbow,
        keypoints.left_wrist,
    )


def right_elbow_angle(keypoints) -> Optional[float]:
    """Calculate the right elbow angle."""
    return calculate_angle(
        keypoints.right_shoulder,
        keypoints.right_elbow,
        keypoints.right_wrist,
    )


def left_knee_angle(keypoints) -> Optional[float]:
    """Calculate the left knee angle."""
    return calculate_angle(
        keypoints.left_hip,
        keypoints.left_knee,
        keypoints.left_ankle,
    )


def right_knee_angle(keypoints) -> Optional[float]:
    """Calculate the right knee angle."""
    return calculate_angle(
        keypoints.right_hip,
        keypoints.right_knee,
        keypoints.right_ankle,
    )


def left_hip_angle(keypoints) -> Optional[float]:
    """Calculate the left hip angle."""
    return calculate_angle(
        keypoints.left_shoulder,
        keypoints.left_hip,
        keypoints.left_knee,
    )


def right_hip_angle(keypoints) -> Optional[float]:
    """Calculate the right hip angle."""
    return calculate_angle(
        keypoints.right_shoulder,
        keypoints.right_hip,
        keypoints.right_knee,
    )