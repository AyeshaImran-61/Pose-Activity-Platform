import numpy as np

from app.pose.keypoints import Keypoint, get_keypoint


keypoints = np.array([
    [100, 100],
    [110, 90],
    [90, 90],
    [80, 100],
    [120, 100],
    [80, 150],
    [120, 150],
    [70, 200],
    [130, 200],
    [60, 250],
    [140, 250],
    [85, 250],
    [115, 250],
    [90, 350],
    [110, 350],
    [90, 450],
    [110, 450],
], dtype=float)

confidences = np.ones(17, dtype=float)

left_shoulder = get_keypoint(
    keypoints,
    confidences,
    Keypoint.LEFT_SHOULDER,
)

print("Left shoulder:", left_shoulder)

low_confidence = confidences.copy()
low_confidence[Keypoint.LEFT_WRIST] = 0.1

left_wrist = get_keypoint(
    keypoints,
    low_confidence,
    Keypoint.LEFT_WRIST,
    min_confidence=0.5,
)

print("Low-confidence left wrist:", left_wrist)