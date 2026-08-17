import numpy as np

from app.activities.running import detect_running


# --------------------------------------------------
# Create a 30-frame sequence
# --------------------------------------------------

sequence = np.zeros(
    (30, 17, 2),
    dtype=float,
)


# --------------------------------------------------
# Simulate strong running movement
# --------------------------------------------------

for frame in range(30):

    # Alternating ankle movement
    left_phase = np.sin(frame * 0.8)
    right_phase = np.sin(frame * 0.8 + np.pi)

    # Left ankle
    sequence[frame, 15] = [
        frame * 0.08,
        1.5 + left_phase * 0.25,
    ]

    # Right ankle
    sequence[frame, 16] = [
        frame * 0.08,
        1.5 + right_phase * 0.25,
    ]

    # Left knee
    sequence[frame, 13] = [
        frame * 0.08,
        0.8 + left_phase * 0.15,
    ]

    # Right knee
    sequence[frame, 14] = [
        frame * 0.08,
        0.8 + right_phase * 0.15,
    ]


# --------------------------------------------------
# Run detector
# --------------------------------------------------

confidence = detect_running(sequence)


print()
print("========== RUNNING TEST ==========")
print("Confidence:", confidence)
print("==================================")


assert confidence >= 0.8

print()
print("Running detector test passed!")