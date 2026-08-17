import numpy as np

from app.activities.engine import ActivityEngine


# Create the activity engine
engine = ActivityEngine()


# --------------------------------------------------
# 1. Create a synthetic standing pose
# --------------------------------------------------

standing_pose = np.full((17, 2), np.nan)

# Left hip
standing_pose[11] = [0.0, 0.0]

# Right hip
standing_pose[12] = [0.3, 0.0]

# Left knee
standing_pose[13] = [0.0, 0.8]

# Right knee
standing_pose[14] = [0.3, 0.8]

# Left ankle
standing_pose[15] = [0.0, 1.6]

# Right ankle
standing_pose[16] = [0.3, 1.6]


# --------------------------------------------------
# 2. Create a 30-frame pose sequence
# --------------------------------------------------

sequence = np.zeros((30, 17, 2), dtype=float)


# Simulate ankle movement across 30 frames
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


# --------------------------------------------------
# 3. Run the Activity Engine
# --------------------------------------------------

result = engine.predict(
    standing_pose,
    sequence,
)


# --------------------------------------------------
# 4. Display result
# --------------------------------------------------

print()
print("========== ACTIVITY RESULT ==========")
print("Activity:", result.name)
print("Confidence:", result.confidence)
print("=====================================")


# --------------------------------------------------
# 5. Basic validation
# --------------------------------------------------

assert result.name in [
    "standing",
    "sitting",
    "walking",
    "unknown",
]

assert 0.0 <= result.confidence <= 1.0

print()
print("Activity engine integration test passed!")