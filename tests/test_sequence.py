import numpy as np

from app.pose.sequence import PoseSequenceBuffer


buffer = PoseSequenceBuffer(max_length=30)

pose = np.zeros((17, 2), dtype=float)

for _ in range(30):
    buffer.add(pose)

print("Buffer length:", buffer.length)
print("Buffer ready:", buffer.is_ready)
print("Sequence shape:", buffer.get().shape)

assert buffer.length == 30
assert buffer.is_ready
assert buffer.get().shape == (30, 17, 2)

# Add another frame.
# The oldest frame should automatically disappear.
buffer.add(np.ones((17, 2)))

assert buffer.length == 30

print("Rolling buffer test passed!")