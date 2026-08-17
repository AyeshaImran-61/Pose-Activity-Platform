import numpy as np

from app.pose.angles import calculate_angle


# A perfect 90-degree angle:
# A
# |
# B ---- C

a = np.array([0.0, 1.0])
b = np.array([0.0, 0.0])
c = np.array([1.0, 0.0])

angle = calculate_angle(a, b, c)

print("Calculated angle:", angle)

assert angle is not None
assert abs(angle - 90.0) < 0.001

print("90-degree angle test passed!")


# Missing point test
missing_angle = calculate_angle(
    a,
    None,
    c,
)

assert missing_angle is None

print("Missing-keypoint test passed!")