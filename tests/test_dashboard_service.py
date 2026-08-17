from app.dashboard.video_service import (
    DashboardVideoService
)


VIDEO_PATH = "test_video.mp4"
OUTPUT_PATH = "dashboard_test_output.mp4"


def main():

    print()
    print("==============================")
    print("DASHBOARD SERVICE TEST")
    print("==============================")
    print()

    service = DashboardVideoService()

    result = service.process_video(
        input_path=VIDEO_PATH,
        output_path=OUTPUT_PATH,
    )

    print()
    print("========== RESULT ==========")

    print(
        "Frames:",
        result["frames_processed"]
    )

    print(
        "Resolution:",
        result["width"],
        "x",
        result["height"]
    )

    print(
        "FPS:",
        result["fps"]
    )

    print(
        "People:",
        result["people_detected"]
    )

    print(
        "Active IDs:",
        result["active_ids"]
    )

    print(
        "Activity counts:",
        result["activity_counts"]
    )

    print(
        "Average confidence:",
        round(
            result["average_confidence"],
            3
        )
    )

    print(
        "Fall alerts:",
        result["fall_alerts"]
    )

    print(
        "Output:",
        result["output_path"]
    )

    print("============================")
    print()

    assert result["frames_processed"] > 0

    assert result["width"] > 0

    assert result["height"] > 0

    assert isinstance(
        result["active_ids"],
        list
    )

    assert isinstance(
        result["activity_counts"],
        dict
    )

    print(
        "Dashboard service test passed!"
    )


if __name__ == "__main__":
    main()