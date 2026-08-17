import numpy as np

from app.vision.activity_processor import ActivityProcessor
from app.activities.fall import detect_fall


def create_fall_sequence():

    sequence = np.zeros(
        (30, 17, 2),
        dtype=np.float32,
    )

    for frame in range(30):

        # =========================================
        # PHASE 1 — UPRIGHT PERSON
        # =========================================

        if frame < 15:

            # Shoulders
            sequence[frame, 5] = [0.45, 0.20]
            sequence[frame, 6] = [0.55, 0.20]

            # Hips
            sequence[frame, 11] = [0.45, 0.60]
            sequence[frame, 12] = [0.55, 0.60]

            # Ankles
            sequence[frame, 15] = [0.45, 0.90]
            sequence[frame, 16] = [0.55, 0.90]

        # =========================================
        # PHASE 2 — FALLING PERSON
        # =========================================

        else:

            progress = (
                (frame - 15) / 14.0
            )

            # Move body downward
            y = 0.20 + (
                progress * 0.50
            )

            # -------------------------------------
            # Shoulders become spread horizontally
            # -------------------------------------

            shoulder_half_width = (
                0.20 + progress * 0.10
            )

            sequence[frame, 5] = [
                0.50 - shoulder_half_width,
                y,
            ]

            sequence[frame, 6] = [
                0.50 + shoulder_half_width,
                y,
            ]

            # -------------------------------------
            # Hips are shifted horizontally
            # -------------------------------------
            #
            # This is important because your
            # fall detector compares the CENTER
            # of shoulders against the CENTER
            # of hips.
            #

            hip_center_x = (
                0.50 - progress * 0.30
            )

            sequence[frame, 11] = [
                hip_center_x - 0.05,
                y + 0.02,
            ]

            sequence[frame, 12] = [
                hip_center_x + 0.05,
                y + 0.02,
            ]

            # -------------------------------------
            # Ankles
            # -------------------------------------

            sequence[frame, 15] = [
                hip_center_x - 0.20,
                y + 0.04,
            ]

            sequence[frame, 16] = [
                hip_center_x + 0.20,
                y + 0.04,
            ]

    return sequence


def main():

    print()
    print("==============================")
    print("FALL ALERT INTEGRATION TEST")
    print("==============================")

    sequence = create_fall_sequence()

    # -----------------------------------------
    # Test fall detector directly first
    # -----------------------------------------

    fall_confidence = detect_fall(
        sequence
    )

    print()
    print(
        f"Fall detector confidence: "
        f"{fall_confidence:.2f}"
    )

    # This confirms the detector itself
    # recognizes our simulated fall.
    assert fall_confidence >= 0.8

    print(
        "Fall detector test passed."
    )

    # -----------------------------------------
    # Test complete ActivityProcessor pipeline
    # -----------------------------------------

    processor = ActivityProcessor(
        sequence_length=30
    )

    for pose in sequence:

        processor.process_person(
            track_id=1,
            pose=pose,
        )

    # -----------------------------------------
    # Get generated alerts
    # -----------------------------------------

    alerts = (
        processor.get_active_alerts()
    )

    print()
    print(
        f"Active fall alerts: "
        f"{len(alerts)}"
    )

    for alert in alerts:

        print(
            f"Person {alert.person_id} | "
            f"Confidence: "
            f"{alert.confidence:.0%} | "
            f"Status: {alert.status}"
        )

    print()

    assert len(alerts) == 1

    assert alerts[0].person_id == 1

    assert alerts[0].confidence >= 0.8

    print(
        "Fall alert integration test passed!"
    )


if __name__ == "__main__":
    main()