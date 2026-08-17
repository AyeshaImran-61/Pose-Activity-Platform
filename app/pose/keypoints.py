from enum import IntEnum
from typing import Optional

import numpy as np


class Keypoint(IntEnum):
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16


KEYPOINT_NAMES = {
    keypoint.value: keypoint.name
    for keypoint in Keypoint
}


def get_keypoint(
    keypoints: np.ndarray,
    confidences: np.ndarray,
    keypoint: Keypoint,
    min_confidence: float = 0.5,
) -> Optional[np.ndarray]:
    """
    Return a keypoint's (x, y) coordinates if its confidence
    is above the configured threshold.

    Returns None when the keypoint is missing or unreliable.
    """

    index = keypoint.value

    if index >= len(keypoints) or index >= len(confidences):
        return None

    confidence = float(confidences[index])

    if confidence < min_confidence:
        return None

    point = np.asarray(keypoints[index], dtype=float)

    if point.shape != (2,) or not np.all(np.isfinite(point)):
        return None

    return point