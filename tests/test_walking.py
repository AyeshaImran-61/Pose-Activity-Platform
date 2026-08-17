import numpy as np

from app.activities.walking import detect_walking


# 30-frame synthetic sequence
sequence = np.zeros((30, 17, 2), dtype=float)


# Simulate ankle movement over time.
for frame in range(30):

    # Left ankle
    sequence[frame, 15] = [
        frame * 0.04,
        1.5,
    ]

    # Right ankle
    sequence[frame, 16] = [
        frame * 0.04,
        1.5,
    ]


confidence = detect_walking(sequence)

print("Walking confidence:", confidence)

assert confidence > 0.5

print("Walking detector test passed!")