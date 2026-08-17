from dataclasses import dataclass

import numpy as np

from app.activities.bending import detect_bending
from app.activities.fall import detect_fall
from app.activities.hand_raised import detect_hand_raised
from app.activities.running import detect_running
from app.activities.sitting import detect_sitting
from app.activities.standing import detect_standing
from app.activities.walking import detect_walking


@dataclass
class ActivityResult:
    name: str
    confidence: float


class ActivityEngine:
    """
    Central activity-recognition engine.

    Combines individual activity detectors and
    returns the strongest prediction.
    """

    def __init__(
        self,
        minimum_confidence: float = 0.5,
    ):
        self.minimum_confidence = minimum_confidence

    def predict(
        self,
        pose: np.ndarray,
        sequence: np.ndarray | None = None,
    ) -> ActivityResult:
        """
        Predict the activity of a person.

        Parameters
        ----------
        pose:
            Current normalized pose with shape (17, 2).

        sequence:
            Temporal pose sequence with shape
            (frames, 17, 2).

        Returns
        -------
        ActivityResult
            Activity name and confidence.
        """

        candidates = [
            ActivityResult(
                name="standing",
                confidence=detect_standing(pose),
            ),

            ActivityResult(
                name="sitting",
                confidence=detect_sitting(pose),
            ),

            ActivityResult(
                name="hand_raised",
                confidence=detect_hand_raised(pose),
            ),

            ActivityResult(
                name="bending",
                confidence=detect_bending(pose),
            ),
        ]

        # ---------------------------------------------
        # Sequence-based activities
        # ---------------------------------------------

        if (
            sequence is not None
            and len(sequence) >= 2
        ):

            candidates.append(
                ActivityResult(
                    name="walking",
                    confidence=detect_walking(
                        sequence
                    ),
                )
            )

            candidates.append(
                ActivityResult(
                    name="running",
                    confidence=detect_running(
                        sequence
                    ),
                )
            )

            candidates.append(
                ActivityResult(
                    name="fall",
                    confidence=detect_fall(
                        sequence
                    ),
                )
            )

        # ---------------------------------------------
        # Select strongest prediction
        # ---------------------------------------------

        best = max(
            candidates,
            key=lambda result: result.confidence,
        )

        # ---------------------------------------------
        # Minimum confidence threshold
        # ---------------------------------------------

        if (
            best.confidence
            < self.minimum_confidence
        ):
            return ActivityResult(
                name="unknown",
                confidence=best.confidence,
            )

        return best