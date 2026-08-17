from app.analytics.activity_history import (
    ActivityHistory
)


def main():

    history = ActivityHistory()

    # Simulate Person 1
    history.update(
        person_id=1,
        activity="sitting",
        confidence=0.91,
    )

    history.update(
        person_id=1,
        activity="sitting",
        confidence=0.93,
    )

    history.update(
        person_id=1,
        activity="standing",
        confidence=0.88,
    )

    # Simulate Person 2
    history.update(
        person_id=2,
        activity="walking",
        confidence=0.95,
    )

    print()
    print(
        "=============================="
    )
    print(
        "ACTIVITY HISTORY TEST"
    )
    print(
        "=============================="
    )

    print(
        "Active IDs:",
        history.get_active_ids(),
    )

    print(
        "Person 1 history:",
        history.get_person_history(1),
    )

    print(
        "Person 2 latest:",
        history.get_latest(2),
    )

    print()
    print("SUMMARY")
    print(
        history.get_summary()
    )

    print()
    print(
        "Activity history test passed!"
    )


if __name__ == "__main__":
    main()