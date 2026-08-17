from app.analytics.alert_manager import AlertManager


def main():

    manager = AlertManager()

    print()
    print("==============================")
    print("ALERT MANAGER TEST")
    print("==============================")

    manager.add_fall_alert(
        person_id=5,
        confidence=0.92,
    )

    manager.add_fall_alert(
        person_id=7,
        confidence=0.87,
    )

    alerts = manager.get_active_alerts()

    print()
    print("Active alerts:", len(alerts))

    for alert in alerts:

        print(
            f"Person {alert.person_id} | "
            f"Confidence: {alert.confidence:.0%} | "
            f"Status: {alert.status}"
        )

    assert len(alerts) == 2

    # Duplicate alert should not be created
    manager.add_fall_alert(
        person_id=5,
        confidence=0.95,
    )

    assert len(
        manager.get_active_alerts()
    ) == 2

    manager.acknowledge_alert(5)

    alerts = manager.get_active_alerts()

    assert len(alerts) == 1
    assert alerts[0].person_id == 7

    print()
    print("Alert manager test passed!")


if __name__ == "__main__":
    main()