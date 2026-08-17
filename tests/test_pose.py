from ultralytics import YOLO

print("Loading YOLO Pose model...")

model = YOLO("yolo11n-pose.pt")

print("Running pose estimation...")

results = model("test_person.jpg", conf=0.5)

for result in results:
    print(f"Number of detected people: {len(result.boxes)}")

    if result.keypoints is not None:
        print(f"Keypoints shape: {result.keypoints.xy.shape}")

        print("\nFirst person's keypoints:")
        print(result.keypoints.xy[0])

        print("\nFirst person's keypoint confidence:")
        print(result.keypoints.conf[0])

    result.save(filename="pose_result.jpg")

print("\nPose estimation test completed!")
print("Output saved as pose_result.jpg")