from collections import defaultdict
from typing import Dict, List


class ActivityHistory:
    """
    Stores activity information for each tracked person.

    This class is responsible for analytics/history only.
    It does not perform pose estimation or activity recognition.
    """

    def __init__(self):

        # {
        #     person_id: [
        #         {
        #             "activity": "sitting",
        #             "confidence": 0.92,
        #         }
        #     ]
        # }
        self.history: Dict[int, List[dict]] = (
            defaultdict(list)
        )

    def update(
        self,
        person_id: int,
        activity: str,
        confidence: float,
    ):
        """
        Add a new activity observation for a person.
        """

        self.history[person_id].append(
            {
                "activity": activity,
                "confidence": float(
                    confidence
                ),
            }
        )

    def get_person_history(
        self,
        person_id: int,
    ) -> List[dict]:
        """
        Return the complete activity history
        for one person.
        """

        return self.history.get(
            person_id,
            [],
        )

    def get_latest(
        self,
        person_id: int,
    ):
        """
        Return the latest activity observation.
        """

        history = self.get_person_history(
            person_id
        )

        if not history:
            return None

        return history[-1]

    def get_active_ids(self):
        """
        Return all tracked person IDs.
        """

        return list(
            self.history.keys()
        )

    def get_summary(self):
        """
        Generate a simple summary for all tracked people.
        """

        summary = {}

        for person_id, records in (
            self.history.items()
        ):

            if not records:
                continue

            latest = records[-1]

            activity_counts = {}

            for record in records:

                activity = record[
                    "activity"
                ]

                activity_counts[activity] = (
                    activity_counts.get(
                        activity,
                        0,
                    )
                    + 1
                )

            summary[person_id] = {
                "latest_activity": latest[
                    "activity"
                ],
                "latest_confidence": latest[
                    "confidence"
                ],
                "total_observations": len(
                    records
                ),
                "activity_counts": (
                    activity_counts
                ),
            }

        return summary