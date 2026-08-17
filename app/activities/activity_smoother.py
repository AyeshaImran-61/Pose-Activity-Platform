from collections import Counter, deque
from dataclasses import dataclass


@dataclass
class SmoothedActivity:
    name: str
    confidence: float


class ActivitySmoother:
    """
    Stabilizes noisy activity predictions over time.
    """

    def __init__(
        self,
        window_size: int = 5,
        minimum_votes: int = 3,
    ):
        self.window_size = window_size
        self.minimum_votes = minimum_votes

        self.history = deque(
            maxlen=window_size
        )

        self.confidences = deque(
            maxlen=window_size
        )

    def update(
        self,
        activity: str,
        confidence: float,
    ) -> SmoothedActivity:

        self.history.append(activity)
        self.confidences.append(confidence)

        counts = Counter(self.history)

        most_common_activity, votes = (
            counts.most_common(1)[0]
        )

        if votes < self.minimum_votes:
            return SmoothedActivity(
                name="unknown",
                confidence=0.0,
            )

        relevant_confidences = [
            conf
            for act, conf in zip(
                self.history,
                self.confidences,
            )
            if act == most_common_activity
        ]

        average_confidence = (
            sum(relevant_confidences)
            / len(relevant_confidences)
        )

        return SmoothedActivity(
            name=most_common_activity,
            confidence=average_confidence,
        )

    def reset(self) -> None:
        """Clear the smoothing history."""

        self.history.clear()
        self.confidences.clear()