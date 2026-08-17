import numpy as np

from app.activities.hand_raised import detect_hand_raised


# --------------------------------------------------
# Create an empty pose
# --------------------------------------------------

pose = np.full((17, 2), np.nan)


# --------------------------------------------------
# Left arm
# --------------------------------------------------

# Left shoulder
pose[5] = [0.0, 0.0]

# Left wrist ABOVE shoulder
pose[9] = [0.0, -0.8]


# --------------------------------------------------
# Right arm
# --------------------------------------------------

# Right shoulder
pose[6] = [0.4, 0.0]

# Right wrist BELOW shoulder
pose[10] = [0.4, 0.8]


# --------------------------------------------------
# Run detector
# --------------------------------------------------

confidence = detect_hand_raised(pose)


print()
print("========== HAND RAISED TEST ==========")
print("Confidence:", confidence)
print("=======================================")


# --------------------------------------------------
# Validate
# --------------------------------------------------

assert confidence >= 0.9

print()
print("Hand raised detector test passed!")
# --------------------------------------------------
# Test normal arm
# --------------------------------------------------

normal_pose = np.full((17, 2), np.nan)

normal_pose[5] = [0.0, 0.0]
normal_pose[9] = [0.0, 0.8]

normal_pose[6] = [0.4, 0.0]
normal_pose[10] = [0.4, 0.8]


normal_confidence = detect_hand_raised(normal_pose)

print()
print("Normal arm confidence:", normal_confidence)

assert normal_confidence == 0.0

print("Normal arm test passed!")