# Pose Activity Platform

Real-Time Human Pose & Activity Analytics using YOLO Pose Estimation, Multi-Person Tracking, Activity Recognition, and Fall Detection.

## 1. Project Overview

The **Pose Activity Platform** is a computer-vision application designed to detect and analyze human activities from uploaded videos and live webcam streams.

The system combines pose estimation, multi-person tracking, activity recognition, temporal analysis, and fall detection into a single interactive dashboard.

The platform provides:

* Uploaded video analysis
* Live webcam analytics
* Human pose detection
* Multi-person tracking
* Activity recognition
* Confidence analysis
* Fall detection
* Activity history
* Safety alerts
* Processed-video playback
* Processed-video download
* Cross-page analysis using shared session state

---

## 2. Problem Statement

Traditional video monitoring requires continuous human observation and can make it difficult to identify activities or safety-related events consistently.

The goal of this project is to develop an automated computer-vision platform capable of:

1. Detecting people in video.
2. Estimating human body poses.
3. Assigning tracking IDs to detected people.
4. Recognizing predefined human activities.
5. Maintaining activity information over time.
6. Detecting potential fall events.
7. Presenting the results through an interactive dashboard.
8. Supporting both uploaded videos and live webcam streams.

---

## 3. Supported Activities

The activity-recognition pipeline supports the activities implemented by the project's activity processor.

Typical supported activities include:

* Standing
* Sitting
* Walking
* Lying
* Unknown

The exact activity labels depend on the activity rules configured in the vision pipeline.

The system can also display activity confidence and activity counts for tracked individuals.

---

## 4. Key Features

### Video Analytics

Users can upload a video and run the complete computer-vision pipeline.

The system:

```text
Input Video
     ↓
Frame Extraction
     ↓
YOLO Pose Detection
     ↓
Multi-Person Tracking
     ↓
Activity Recognition
     ↓
Temporal Analysis
     ↓
Fall Detection
     ↓
Annotated Output Video
     ↓
Analytics Dashboard
```

### Webcam Analytics

The webcam uses the same existing `VideoProcessor` pipeline rather than implementing a separate detection system.

```text
Webcam
   ↓
Video Frame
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
   ↓
Live Metrics
```

Live metrics include:

* Tracked People
* Current Activities
* Average Confidence
* Fall Alerts
* FPS

### Dashboard

The Streamlit dashboard contains:

* Overview
* Webcam Stream
* Video Analytics
* Analytics
* Alerts
* History

### Safety Monitoring

The system reuses the existing fall-detection logic and exposes detected fall alerts through the dashboard.

### Shared Analysis State

After a video is processed, the analysis result is stored in Streamlit session state.

This allows:

```text
Video Analytics
       ↓
analysis_result
       ↓
 ┌─────┼─────────┬─────────┐
 ↓     ↓         ↓         ↓
Overview Analytics Alerts History
```

The user therefore does not need to upload and process the same video again on every page.

---

## 5. System Architecture

```text
                    ┌─────────────────────┐
                    │   User / Operator   │
                    └──────────┬──────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
                 ▼                           ▼
          Uploaded Video                Live Webcam
                 │                           │
                 └─────────────┬─────────────┘
                               ▼
                    ┌─────────────────────┐
                    │   VideoProcessor    │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │ YOLO Pose Detection │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │ Multi-Person        │
                    │ Tracking             │
                    └──────────┬──────────┘
                               │
                ┌──────────────┴──────────────┐
                ▼                             ▼
       Activity Recognition             Fall Detection
                │                             │
                └──────────────┬──────────────┘
                               ▼
                    ┌─────────────────────┐
                    │ Analytics / Alerts  │
                    └──────────┬──────────┘
                               ▼
                    ┌─────────────────────┐
                    │ Streamlit Dashboard │
                    └─────────────────────┘
```

---

## 6. Technology Stack

| Technology                    | Purpose                             |
| ----------------------------- | ----------------------------------- |
| Python                        | Core programming language           |
| Streamlit                     | Interactive dashboard               |
| OpenCV                        | Video and frame processing          |
| Ultralytics YOLO              | Pose estimation                     |
| YOLO11 Pose                   | Human pose detection                |
| ByteTrack / tracking pipeline | Multi-person tracking               |
| PyAV                          | Webcam frame handling               |
| streamlit-webrtc              | Browser webcam streaming            |
| Pandas                        | Analytics data handling             |
| Matplotlib / Streamlit charts | Visualization                       |
| FFmpeg                        | Browser-compatible video conversion |
| imageio-ffmpeg                | FFmpeg integration                  |
| Git / GitHub                  | Version control                     |

---

## 7. Dataset Description

The project uses video data containing human actions and poses for developing and testing the activity-recognition pipeline.

The computer-vision pipeline operates on video frames and extracts human pose information using YOLO Pose estimation.

The project does not depend only on raw image classification. Instead, activity decisions are derived from detected human pose information and temporal observations.

### Dataset Details

Dataset source:

**Project video samples / activity videos used during development and testing.**

Exact dataset size, class distribution, and train/test split should be added here if a formal dataset split was recorded.

---

## 8. Installation

### Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd pose-activity-platform
```

### Create a virtual environment

Windows:

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

The project requires the YOLO pose model used by the application:

```text
yolo11n-pose.pt
```

Place the model in the location expected by the project configuration.

---

## 9. Configuration

The main dashboard configuration is maintained through:

```text
app/dashboard/config.py
```

Important configuration values include:

* Application title
* Application subtitle
* Page icon
* Streamlit layout
* Model configuration

The webcam and dashboard video processing currently use:

```text
yolo11n-pose.pt
```

The model path can be changed in the relevant processor/service configuration if another compatible YOLO pose model is required.

---

## 10. Running the Application

Activate the virtual environment:

```bash
.venv\Scripts\activate
```

Run Streamlit:

```bash
streamlit run app/dashboard/dashboard.py
```

The application opens in the browser.

### Video analysis

1. Open **Video Analytics**.
2. Upload a supported video.
3. Click **Process Video**.
4. Wait for processing to finish.
5. View the processed video.
6. Review analytics.
7. Review safety alerts.
8. Review activity history.
9. Download the processed video if required.

### Webcam analysis

1. Open **Webcam Stream**.
2. Click **START**.
3. Allow browser camera permission.
4. The live stream begins.
5. Pose detection and tracking run on incoming frames.
6. Live metrics are displayed over the video.
7. Click **STOP** when finished.

---

## 11. Activity Rules

Activity recognition is based on pose information and temporal observations rather than a single isolated frame.

The general concept is:

```text
Pose Keypoints
      ↓
Body Geometry
      ↓
Activity Rules
      ↓
Temporal Validation
      ↓
Current Activity
```

Examples of activity interpretation include:

### Standing

A relatively upright body posture with appropriate vertical body geometry.

### Sitting

A posture in which the person's body and leg geometry indicate a seated position.

### Walking

Activity associated with changes in pose/body position across multiple frames.

### Lying

A predominantly horizontal body configuration.

### Unknown

Used when the available pose information does not provide enough evidence for a reliable activity classification.

The exact thresholds are implemented in the project's activity-recognition components.

---

## 12. Evaluation Results

The system was evaluated during development using video and webcam testing.

The evaluation focused on:

* Person detection
* Tracking IDs
* Activity recognition
* Confidence values
* Fall detection
* Video processing
* Webcam operation
* Cross-page state management

### Observed Results

The completed pipeline successfully:

* Processes uploaded videos.
* Generates annotated output videos.
* Tracks detected people.
* Produces activity information.
* Calculates activity confidence.
* Generates fall-alert information.
* Displays analytics through the dashboard.
* Reuses the same analysis result across dashboard pages.
* Runs the same vision pipeline on webcam frames.

Exact quantitative precision, recall, F1-score, or confusion-matrix values should only be added if they were formally measured during evaluation.

---

## 13. Performance Results

The application exposes runtime performance information including:

* Processing FPS for webcam analysis
* Input video FPS
* Number of processed frames
* Average activity confidence
* Number of tracked people
* Number of detected activity types
* Number of fall alerts

For webcam operation, FPS is calculated from frame-processing time.

For uploaded videos, the dashboard reports:

```text
Frames Processed
Resolution
FPS
Processing Status
```

Exact benchmark values depend on the computer hardware, video resolution, model configuration, and number of people in the scene.

---

## 14. Screenshots

Add screenshots of the completed application here.

Recommended screenshots:

### Overview

```text
screenshots/overview.png
```

### Webcam Analytics

```text
screenshots/webcam.png
```

### Video Analytics

```text
screenshots/video-analytics.png
```

### Activity Analytics

```text
screenshots/analytics.png
```

### Safety Alerts

```text
screenshots/alerts.png
```

### Activity History

```text
screenshots/history.png
```

Example Markdown:

```markdown
![Overview](screenshots/overview.png)
![Webcam Analytics](screenshots/webcam.png)
![Video Analytics](screenshots/video-analytics.png)
```

---

## 15. Demo Link

Live demo:

**To be added after deployment.**

```text
<YOUR_DEPLOYED_APPLICATION_URL>
```

If the project is demonstrated locally, it can be launched using:

```bash
streamlit run app/dashboard/dashboard.py
```

---

## 16. Known Limitations

The current system has several practical limitations:

* Pose estimation accuracy depends on image quality.
* Heavy occlusion can reduce detection and tracking reliability.
* Side-view or unusual camera angles can make pose interpretation difficult.
* Very small people in the frame may be harder to detect.
* Poor lighting can affect pose estimation.
* Fast movement can reduce tracking stability.
* Activity classification depends on the available pose information.
* Fall detection can produce false alerts in ambiguous poses.
* Webcam FPS depends on hardware and model-processing speed.
* High-resolution videos require more computational resources.
* Browser webcam functionality depends on camera permissions and WebRTC support.
* Exact activity-classification performance depends on the rules and thresholds used by the project.

---

## 17. Future Improvements

Possible future improvements include:

1. Improve activity-classification thresholds.
2. Add more training/evaluation data.
3. Add formal precision, recall, and F1 evaluation.
4. Improve robustness to occlusion.
5. Improve camera-angle handling.
6. Optimize inference performance.
7. Add GPU acceleration where available.
8. Add configurable activity thresholds.
9. Improve fall-alert temporal validation.
10. Add persistent analytics storage.
11. Add downloadable analytics reports.
12. Add authentication and user management.
13. Add deployment to a production environment.
14. Add additional activity classes.
15. Improve visualization of real-time metrics.

---

## Project Structure

```text
pose-activity-platform/
│
├── app/
│   ├── dashboard/
│   │   ├── dashboard.py
│   │   ├── video_service.py
│   │   └── config.py
│   │
│   └── vision/
│       ├── video_processor.py
│       ├── pose detection components
│       ├── tracking components
│       ├── activity recognition components
│       └── fall detection components
│
├── models/
│   └── yolo11n-pose.pt
│
├── tests/
│
├── requirements.txt
├── README.md
└── ...
```

---

## Processing Pipeline

The complete system can be summarized as:

```text
Video / Webcam
      ↓
Frame Acquisition
      ↓
YOLO11 Pose Estimation
      ↓
Person Detection
      ↓
Multi-Person Tracking
      ↓
Track Management
      ↓
Activity Recognition
      ↓
Temporal Validation
      ↓
Fall Detection
      ↓
Analytics
      ↓
Streamlit Dashboard
```

---

## Conclusion

The Pose Activity Platform provides an end-to-end computer-vision solution for human pose and activity analytics.

The major design principle is reuse: both uploaded videos and webcam streams use the same underlying `VideoProcessor` pipeline. This avoids maintaining separate detection, tracking, activity-recognition, and fall-detection systems.

The resulting platform provides both real-time webcam monitoring and post-processing video analytics through a unified Streamlit dashboard.
