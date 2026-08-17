from typing import Optional

import numpy as np


def normalize_pose(
    keypoints: np.ndarray,
    confidences: np.ndarray,
    min_confidence: float = 0.5,
) -> Optional[np.ndarray]:
    """
    Normalize a 17-keypoint pose.

    Strategy:
    1. Use the midpoint between left and right hips as the origin.
    2. Scale coordinates using shoulder width.
    3. Preserve missing/unreliable keypoints as NaN.

    Returns:
        Array of shape (17, 2), or None if normalization
        cannot be performed.
    """

    keypoints = np.asarray(keypoints, dtype=float)
    confidences = np.asarray(confidences, dtype=float)

    if keypoints.shape != (17, 2):
        return None

    if confidences.shape != (17,):
        return None

    # YOLO keypoint indices
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_HIP = 11
    RIGHT_HIP = 12

    # Required reference points must be reliable
    required = [
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_HIP,
        RIGHT_HIP,
    ]

    for index in required:
        if confidences[index] < min_confidence:
            return None

        if not np.all(np.isfinite(keypoints[index])):
            return None

    # Hip center becomes the origin
    hip_center = (
        keypoints[LEFT_HIP] + keypoints[RIGHT_HIP]
    ) / 2.0

    # Shoulder width is our scale
    shoulder_width = np.linalg.norm(
        keypoints[LEFT_SHOULDER]
        - keypoints[RIGHT_SHOULDER]
    )

    if shoulder_width <= 1e-6:
        return None

    normalized = np.full_like(keypoints, np.nan)

    for i in range(17):
        if (
            confidences[i] >= min_confidence
            and np.all(np.isfinite(keypoints[i]))
        ):
            normalized[i] = (
                keypoints[i] - hip_center
            ) / shoulder_width

    return normalized