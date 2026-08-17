from dataclasses import dataclass
from datetime import datetime


@dataclass
class FallAlert:
    person_id: int
    confidence: float
    timestamp: datetime
    status: str = "ACTIVE"


class AlertManager:
    """
    Manages fall-detection alerts for tracked people.
    """

    def __init__(self):
        self.alerts: list[FallAlert] = []

    def add_fall_alert(
        self,
        person_id: int,
        confidence: float,
    ) -> None:

        # Avoid repeatedly creating the same alert
        # for the same person.
        for alert in self.alerts:

            if (
                alert.person_id == person_id
                and alert.status == "ACTIVE"
            ):
                return

        self.alerts.append(
            FallAlert(
                person_id=person_id,
                confidence=float(confidence),
                timestamp=datetime.now(),
            )
        )

    def get_active_alerts(self):
        return [
            alert
            for alert in self.alerts
            if alert.status == "ACTIVE"
        ]

    def acknowledge_alert(
        self,
        person_id: int,
    ) -> None:

        for alert in self.alerts:

            if (
                alert.person_id == person_id
                and alert.status == "ACTIVE"
            ):
                alert.status = "ACKNOWLEDGED"

    def clear(self) -> None:
        self.alerts.clear()