import numpy as np

from app.activities.engine import ActivityEngine
from app.vision.person_state import PersonStateManager
from app.analytics.alert_manager import AlertManager
from app.activities.fall import detect_fall


class ActivityProcessor:
    """
    Connects person tracking state with activity recognition.

    Each tracking ID gets its own:
        - pose history
        - activity prediction
        - activity smoother
        - fall detection & alerts
    """

    def __init__(
        self,
        sequence_length: int = 30,
    ):

        self.person_manager = PersonStateManager(
            sequence_length=sequence_length
        )

        self.activity_engine = ActivityEngine()
        self.alert_manager = AlertManager()

    def process_person(
        self,
        track_id: int,
        pose: np.ndarray,
    ):
        """
        Process one tracked person's pose.
        """

        person = self.person_manager.get_or_create(
            track_id
        )

        person.add_pose(pose)

        # ---------------------------------------------
        # Wait until enough temporal data exists
        # ---------------------------------------------

        if not person.is_ready:

            return {
                "track_id": track_id,
                "activity": "collecting",
                "confidence": 0.0,
                "frames": person.total_frames,
                "fall_detected": False,
                "fall_confidence": 0.0,
            }

        # ---------------------------------------------
        # Activity recognition
        # ---------------------------------------------

        result = self.activity_engine.predict(
            pose,
            person.sequence,
        )

        # ---------------------------------------------
        # Fall detection & Alert generation
        # ---------------------------------------------

        sequence = person.sequence
        fall_confidence = detect_fall(sequence)
        fall_detected = fall_confidence >= 0.8

        if fall_detected:
            self.alert_manager.add_fall_alert(
                person_id=track_id,
                confidence=fall_confidence,
            )

        # ---------------------------------------------
        # Smooth prediction
        # ---------------------------------------------

        person.update_activity(
            result.name,
            result.confidence,
        )

        return {
            "track_id": track_id,
            "activity": person.current_activity,
            "confidence": person.activity_confidence,
            "frames": person.total_frames,
            "fall_detected": fall_detected,
            "fall_confidence": fall_confidence,
        }

    def get_active_people(self):
        """
        Return a dashboard-friendly snapshot of
        all currently tracked people.
        """

        people = {}

        for track_id, person in (
            self.person_manager._people.items()
        ):

            people[int(track_id)] = {
                "track_id": int(track_id),
                "activity": person.current_activity,
                "confidence": float(
                    person.activity_confidence
                ),
                "frames": int(
                    person.total_frames
                ),
            }

        return people

    def remove_person(
        self,
        track_id: int,
    ) -> None:

        self.person_manager.remove(
            track_id
        )

    def get_active_alerts(self):
        return self.alert_manager.get_active_alerts()

    def reset(self) -> None:

        self.person_manager.clear()