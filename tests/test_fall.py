import numpy as np

from app.activities.fall import detect_fall


# --------------------------------------------------
# Create 30-frame sequence
# --------------------------------------------------

sequence = np.zeros(
    (30, 17, 2),
    dtype=float,
)


# --------------------------------------------------
# Simulate a person falling
# --------------------------------------------------

for frame in range(30):

    progress = frame / 29.0

    # Before the fall:
    # torso is upright.
    #
    # During the fall:
    # torso moves downward and becomes horizontal.

    shoulder_x = 0.5 + progress * 0.35
    shoulder_y = -0.5 + progress * 1.0

    hip_x = 0.5 + progress * 0.10
    hip_y = 0.0 + progress * 0.8

    # Shoulders
    sequence[frame, 5] = [
        shoulder_x - 0.1,
        shoulder_y,
    ]

    sequence[frame, 6] = [
        shoulder_x + 0.1,
        shoulder_y,
    ]

    # Hips
    sequence[frame, 11] = [
        hip_x - 0.1,
        hip_y,
    ]

    sequence[frame, 12] = [
        hip_x + 0.1,
        hip_y,
    ]

    # Ankles
    sequence[frame, 15] = [
        hip_x - 0.1,
        hip_y + 0.8,
    ]

    sequence[frame, 16] = [
        hip_x + 0.1,
        hip_y + 0.8,
    ]


# --------------------------------------------------
# Run detector
# --------------------------------------------------

confidence = detect_fall(sequence)


print()
print("========== FALL TEST ==========")
print("Confidence:", confidence)
print("===============================")


assert confidence >= 0.8

print()
print("Fall detector test passed!")
# --------------------------------------------------
# Test normal upright movement
# --------------------------------------------------

normal_sequence = np.zeros(
    (30, 17, 2),
    dtype=float,
)

for frame in range(30):

    # Stable upright torso
    normal_sequence[frame, 5] = [
        0.4,
        -0.5,
    ]

    normal_sequence[frame, 6] = [
        0.6,
        -0.5,
    ]

    normal_sequence[frame, 11] = [
        0.4,
        0.0,
    ]

    normal_sequence[frame, 12] = [
        0.6,
        0.0,
    ]


normal_confidence = detect_fall(
    normal_sequence
)

print()
print(
    "Normal sequence confidence:",
    normal_confidence,
)

assert normal_confidence < 0.8

print("Normal sequence test passed!")