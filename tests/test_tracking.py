import cv2

from app.vision.pose_estimator import PoseEstimator


VIDEO_PATH = "test_video.mp4"
OUTPUT_PATH = "tracking_result.mp4"


estimator = PoseEstimator(
    model_path="yolo11n-pose.pt",
    confidence=0.5,
)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(
        f"Could not open video: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 30.0

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height),
)

frame_count = 0
frames_with_ids = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    results = estimator.track(frame, persist=True)

    if results:
        result = results[0]

        if result.boxes is not None:
            boxes = result.boxes

            if boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()

                frames_with_ids += 1

                for track_id in track_ids:
                    print(
                        f"Frame {frame_count}: "
                        f"Person ID = {track_id}"
                    )

        annotated_frame = result.plot()

    else:
        annotated_frame = frame

    writer.write(annotated_frame)

    frame_count += 1

cap.release()
writer.release()

print()
print("Tracking test completed!")
print("Frames processed:", frame_count)
print("Frames with tracking IDs:", frames_with_ids)
print("Output:", OUTPUT_PATH)