import numpy as np

from app.pose.normalization import normalize_pose


# Create a simple synthetic 17-keypoint pose
keypoints = np.array([
    [100, 100],  # nose
    [95, 90],
    [105, 90],
    [90, 100],
    [110, 100],
    [80, 150],   # left shoulder
    [120, 150],  # right shoulder
    [70, 200],
    [130, 200],
    [60, 250],
    [140, 250],
    [85, 250],   # left hip
    [115, 250],  # right hip
    [90, 350],
    [110, 350],
    [90, 450],
    [110, 450],
], dtype=float)

confidences = np.ones(17)

normalized = normalize_pose(
    keypoints,
    confidences,
    min_confidence=0.5,
)

assert normalized is not None
assert normalized.shape == (17, 2)

print("Normalized pose shape:", normalized.shape)
print("Normalized hip center:",
      (normalized[11] + normalized[12]) / 2)

print("Pose normalization test passed!")