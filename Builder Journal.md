# Builder Journal

## Pose Activity Platform

### What I Built

I built a real-time Pose Activity Platform that combines human pose estimation, multi-person tracking, activity recognition, and fall detection into an interactive Streamlit dashboard.

The platform supports both uploaded videos and live webcam streams. Uploaded videos are processed frame by frame and converted into browser-compatible output videos. The webcam uses the same existing computer-vision pipeline so that detection, tracking, activity recognition, and fall detection remain consistent across both input sources.

The dashboard provides Overview, Webcam Stream, Video Analytics, Analytics, Alerts, and History pages. Shared session state allows the result of one video-processing operation to be reused across multiple pages without uploading the same video again.

### Most Difficult Pose-Estimation Problem

The most difficult problem was maintaining reliable activity interpretation when the detected pose was incomplete or ambiguous. Pose estimation does not always provide equally reliable keypoints because people can be partially occluded, appear at different angles, or move quickly.

This affected downstream activity recognition because incorrect or incomplete pose information can result in an incorrect activity decision.

### Activities That Were Easiest to Detect

Clearly distinguishable static activities were generally easier to recognize because their body geometry remains relatively stable across frames.

Standing was one of the easiest activities because the person usually has a clearly upright posture with recognizable body proportions.

Sitting and lying can also become relatively clear when the complete body is visible and the camera angle is suitable.

### Activities That Were Hardest to Detect

Activities involving movement or ambiguous body configurations were harder to classify.

Walking is more challenging because the pose changes continuously and individual frames may resemble other activities.

Fall detection is also difficult because a fall is an event rather than simply a single static posture. A temporary unusual pose should not automatically be treated as a fall.

### False Alerts Encountered

False alerts can occur when a person temporarily adopts a posture that resembles a fall or when pose estimation becomes unstable.

For example, crouching, bending, sitting down quickly, or partial occlusion can create body configurations that resemble a fallen person.

This demonstrated the importance of using temporal information instead of making safety decisions from a single frame.

### Effect of Camera Angle

Camera angle had a significant effect on pose-estimation quality.

A relatively clear frontal or slightly angled view generally provides better body-keypoint visibility. Strong side views, extreme camera angles, occlusion, and people positioned far from the camera can make keypoint detection less reliable.

This directly affects activity recognition because the activity rules depend on the detected body geometry.

### How Temporal Logic Improved Performance

Temporal logic improved the stability of activity recognition by considering observations across multiple frames rather than immediately changing the activity based on one prediction.

This is particularly important for fall detection. A single unusual pose may be noise, while a consistent sequence of posture changes provides stronger evidence of an actual event.

The temporal approach therefore reduces unstable activity switching and helps prevent individual noisy frames from immediately generating safety alerts.

### Main System Bottleneck

The main bottleneck is computational cost during frame processing.

Each frame may require pose estimation, tracking, activity analysis, and fall-detection processing. Webcam performance therefore depends heavily on the available CPU/GPU, video resolution, number of people, and model size.

Higher-resolution input and multiple people increase the amount of work required per frame.

### Most Useful Experiment

The most useful experiment was integrating the webcam with the same `VideoProcessor` used for uploaded videos.

Instead of creating a separate webcam detection implementation, the webcam feeds frames into the existing pipeline:

```text
Webcam
   ↓
VideoProcessor
   ↓
Pose Detection
   ↓
Tracking
   ↓
Activity Recognition
   ↓
Fall Detection
```

This demonstrated that the architecture could support multiple input sources while keeping the core computer-vision logic centralized.

Another useful improvement was converting the processed OpenCV video into H.264 MP4 using FFmpeg so that the browser could display the generated video reliably.

### What I Would Redesign

If I redesigned the system, I would place greater emphasis on performance optimization and formal evaluation from the beginning.

I would introduce a dedicated benchmarking stage to measure:

* Detection accuracy
* Tracking accuracy
* Activity precision
* Activity recall
* F1-score
* Fall-detection precision
* False-alert rate
* Processing FPS

I would also improve robustness to camera-angle changes and occlusion and make activity thresholds configurable rather than relying on fixed values.

For production deployment, I would additionally separate the real-time processing layer from the dashboard interface and consider GPU-based inference for better scalability.

### Goals for Week 6

The next stage should focus on making the completed system more robust and production-ready.

My main goals are:

1. Perform systematic evaluation of activity recognition.
2. Measure precision, recall, and F1-score.
3. Measure fall-detection false-positive and false-negative behavior.
4. Benchmark webcam FPS under different conditions.
5. Test different camera angles.
6. Test scenes containing multiple people.
7. Improve handling of occlusion.
8. Optimize processing performance.
9. Improve documentation and deployment.
10. Collect additional screenshots and final testing evidence.

## Final Reflection

The most important lesson from this project was that a reliable computer-vision system is not only about selecting a strong pose-estimation model. The complete pipeline matters: detection, tracking, temporal reasoning, activity rules, fall detection, performance, and user interface all affect the final result.

Reusing one central vision pipeline for both uploaded videos and webcam input also made the system cleaner, easier to maintain, and less likely to produce inconsistent results between different modes.
