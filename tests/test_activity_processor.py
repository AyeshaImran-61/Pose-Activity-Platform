import numpy as np

from app.vision.activity_processor import (
    ActivityProcessor,
)


processor = ActivityProcessor(
    sequence_length=30
)


# --------------------------------------------------
# Create two different synthetic people
# --------------------------------------------------

pose_person_1 = np.zeros(
    (17, 2),
    dtype=float,
)

pose_person_2 = np.ones(
    (17, 2),
    dtype=float,
)


# --------------------------------------------------
# Process both people for 30 frames
# --------------------------------------------------

result_1 = None
result_2 = None

for frame in range(30):

    result_1 = processor.process_person(
        track_id=1,
        pose=pose_person_1,
    )

    result_2 = processor.process_person(
        track_id=2,
        pose=pose_person_2,
    )


# --------------------------------------------------
# Display results
# --------------------------------------------------

print()
print("========== ACTIVITY PROCESSOR ==========")

print(
    "Person 1:",
    result_1
)

print(
    "Person 2:",
    result_2
)

print(
    "Active IDs:",
    processor.person_manager.active_ids
)

print(
    "Person 1 frames:",
    processor.person_manager
    .get(1)
    .total_frames
)

print(
    "Person 2 frames:",
    processor.person_manager
    .get(2)
    .total_frames
)

print(
    "Person 1 history shape:",
    processor.person_manager
    .get(1)
    .sequence.shape
)

print(
    "Person 2 history shape:",
    processor.person_manager
    .get(2)
    .sequence.shape
)

print(
    "========================================"
)


# --------------------------------------------------
# Validate
# --------------------------------------------------

assert 1 in processor.person_manager.active_ids
assert 2 in processor.person_manager.active_ids

assert (
    processor.person_manager
    .get(1)
    .total_frames == 30
)

assert (
    processor.person_manager
    .get(2)
    .total_frames == 30
)

assert (
    processor.person_manager
    .get(1)
    .sequence.shape
    == (30, 17, 2)
)

assert (
    processor.person_manager
    .get(2)
    .sequence.shape
    == (30, 17, 2)
)


# Make sure the histories remain independent.
assert np.all(
    processor.person_manager
    .get(1)
    .sequence == 0
)

assert np.all(
    processor.person_manager
    .get(2)
    .sequence == 1
)


print()
print(
    "Per-person activity pipeline test passed!"
)