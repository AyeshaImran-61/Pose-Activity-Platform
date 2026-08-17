import numpy as np

from app.activities.bending import detect_bending


# --------------------------------------------------
# Create a synthetic bending pose
# --------------------------------------------------

pose = np.full((17, 2), np.nan)


# Shoulder center approximately:
# (0.5, -0.2)

pose[5] = [0.3, -0.2]   # left shoulder
pose[6] = [0.7, -0.2]   # right shoulder


# Hip center:
# (0.0, 0.0)

pose[11] = [-0.2, 0.0]   # left hip
pose[12] = [0.2, 0.0]    # right hip


# --------------------------------------------------
# Run detector
# --------------------------------------------------

confidence = detect_bending(pose)


print()
print("========== BENDING TEST ==========")
print("Confidence:", confidence)
print("==================================")


# --------------------------------------------------
# Validate
# --------------------------------------------------

assert confidence >= 0.7

print()
print("Bending detector test passed!")
# --------------------------------------------------
# Test an upright pose
# --------------------------------------------------

upright_pose = np.full((17, 2), np.nan)

upright_pose[5] = [0.3, -1.0]
upright_pose[6] = [0.7, -1.0]

upright_pose[11] = [0.3, 0.0]
upright_pose[12] = [0.7, 0.0]


upright_confidence = detect_bending(
    upright_pose
)

print()
print("Upright confidence:", upright_confidence)

assert upright_confidence < 0.5

print("Upright pose test passed!")