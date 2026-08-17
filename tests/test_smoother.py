from app.activities.activity_smoother import (
    ActivitySmoother,
)


smoother = ActivitySmoother(
    window_size=5,
    minimum_votes=3,
)


predictions = [
    ("standing", 0.9),
    ("standing", 0.8),
    ("walking", 0.7),
    ("standing", 0.9),
    ("standing", 0.95),
]


print()
print("========== SMOOTHING TEST ==========")

result = None

for activity, confidence in predictions:

    result = smoother.update(
        activity,
        confidence,
    )

    print(
        f"Input: {activity:10s} "
        f"{confidence:.2f}"
        f"  →  "
        f"Stable: {result.name:10s}"
        f" {result.confidence:.2f}"
    )


print("====================================")


assert result.name == "standing"

print()
print("Temporal smoothing test passed!")
# --------------------------------------------------
# Test noisy prediction
# --------------------------------------------------

smoother.reset()

sequence = [
    ("standing", 0.9),
    ("standing", 0.9),
    ("standing", 0.9),
    ("walking", 1.0),
    ("standing", 0.9),
]


result = None

for activity, confidence in sequence:

    result = smoother.update(
        activity,
        confidence,
    )


print()
print("After noisy walking prediction:")
print("Stable activity:", result.name)
print("Confidence:", result.confidence)


assert result.name == "standing"

print("Noise resistance test passed!")