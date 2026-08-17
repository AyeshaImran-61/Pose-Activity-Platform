import numpy as np

from app.vision.person_state import PersonStateManager


manager = PersonStateManager(sequence_length=30)

pose_1 = np.zeros((17, 2))
pose_2 = np.ones((17, 2))


# Create person 1
person_1 = manager.get_or_create(1)

# Create person 2
person_2 = manager.get_or_create(2)


# Add different poses to each person
for _ in range(30):
    person_1.add_pose(pose_1)
    person_2.add_pose(pose_2)


print("Active IDs:", manager.active_ids)

print("Person 1 ready:", person_1.is_ready)
print("Person 2 ready:", person_2.is_ready)

print("Person 1 sequence shape:", person_1.sequence.shape)
print("Person 2 sequence shape:", person_2.sequence.shape)


assert manager.active_ids == [1, 2]

assert person_1.is_ready
assert person_2.is_ready

assert person_1.sequence.shape == (30, 17, 2)
assert person_2.sequence.shape == (30, 17, 2)

# Make sure histories are independent
assert np.all(person_1.sequence == 0)
assert np.all(person_2.sequence == 1)

print("Person state manager test passed!")