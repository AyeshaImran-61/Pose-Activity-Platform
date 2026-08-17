import cv2

from app.vision.video_processor import VideoProcessor


VIDEO_PATH = "test_video.mp4"


def main():

    processor = VideoProcessor(
        model_path="yolo11n-pose.pt"
    )

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {VIDEO_PATH}"
        )

    frame_count = 0

    print()
    print("==============================")
    print("VIDEO ANALYTICS TEST")
    print("==============================")
    print()

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        processor.process_frame(
            frame
        )

        frame_count += 1

        # Test only the first 100 frames
        if frame_count >= 100:
            break

    cap.release()

    # ---------------------------------------------
    # Print analytics
    # ---------------------------------------------

    print()
    print("==============================")
    print("ANALYTICS RESULT")
    print("==============================")

    print(
        "Frames processed:",
        frame_count,
    )

    print(
        "Active IDs:",
        processor.get_active_ids(),
    )

    print()

    print(
        "Activity Summary:"
    )

    summary = (
        processor.get_activity_summary()
    )

    for person_id, data in summary.items():

        print()
        print(
            f"Person {person_id}"
        )

        print(
            "Latest activity:",
            data["latest_activity"],
        )

        print(
            "Latest confidence:",
            round(
                data["latest_confidence"],
                3,
            ),
        )

        print(
            "Total observations:",
            data["total_observations"],
        )

        print(
            "Activity counts:",
            data["activity_counts"],
        )

    print()
    print(
        "Video analytics integration test passed!"
    )


if __name__ == "__main__":
    main()