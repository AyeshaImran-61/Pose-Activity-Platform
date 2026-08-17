from pathlib import Path
import subprocess
import time
from collections import deque

import cv2
import imageio_ffmpeg

from app.vision.video_processor import VideoProcessor


class DashboardVideoService:
    """
    Connects the Streamlit dashboard with the existing
    computer-vision processing pipeline.

    Supports:
        1. Complete uploaded-video processing
        2. Single-frame webcam processing
        3. Live tracking/activity/fall metrics
        4. Browser-compatible H.264 MP4 conversion

    IMPORTANT:
    The actual computer-vision logic remains inside VideoProcessor.
    This service only connects that pipeline to the dashboard.
    """

    def __init__(
        self,
        model_path: str = "yolo11n-pose.pt",
    ):
        self.model_path = model_path
        self.processor = VideoProcessor(
            model_path=model_path
        )

        # --------------------------------------------------------
        # Webcam FPS calculation
        # --------------------------------------------------------

        self._webcam_timestamps = deque(
            maxlen=30
        )

        self._webcam_frame_count = 0

    # ============================================================
    # PROCESSOR RESET
    # ============================================================

    def reset_trackers(self):
        """
        Reset the CV processor by creating a fresh VideoProcessor.

        This is intentionally used before starting a NEW video
        analysis so previous tracking IDs do not leak into it.
        """

        self.processor = VideoProcessor(
            model_path=self.model_path
        )

        self._webcam_timestamps.clear()
        self._webcam_frame_count = 0

    def reset(self):
        """
        Backward-compatible reset method.
        """

        self.reset_trackers()

    # ============================================================
    # FALL ALERT NORMALIZATION
    # ============================================================

    def _get_fall_alerts(self):
        """
        Retrieve fall alerts from the existing CV pipeline.

        No new fall-detection logic is created here.
        """

        if hasattr(
            self.processor,
            "get_fall_alerts"
        ):
            raw_alerts = (
                self.processor.get_fall_alerts()
            )

        elif hasattr(
            self.processor.activity_processor,
            "get_active_alerts"
        ):
            raw_alerts = (
                self.processor
                .activity_processor
                .get_active_alerts()
            )

        else:
            raw_alerts = []

        if raw_alerts is None:
            return []

        normalized_alerts = []

        for alert in raw_alerts:

            if isinstance(alert, dict):

                normalized_alerts.append(
                    alert
                )

            else:

                normalized_alerts.append(
                    {
                        "person_id": getattr(
                            alert,
                            "person_id",
                            None,
                        ),

                        "confidence": float(
                            getattr(
                                alert,
                                "confidence",
                                0.0,
                            )
                        ),

                        "timestamp": str(
                            getattr(
                                alert,
                                "timestamp",
                                "",
                            )
                        ),

                        "frame": getattr(
                            alert,
                            "frame",
                            0,
                        ),

                        "status": getattr(
                            alert,
                            "status",
                            "ACTIVE",
                        ),
                    }
                )

        return normalized_alerts

    # ============================================================
    # CURRENT PEOPLE / ACTIVITY STATE
    # ============================================================

    def _get_people_state(self):
        """
        Build the current state of all active tracked people.
        """

        try:
            active_ids = (
                self.processor.get_active_ids()
            )
        except Exception:
            active_ids = []

        people = []

        try:
            person_manager = (
                self.processor
                .activity_processor
                .person_manager
            )
        except Exception:
            person_manager = None

        if person_manager is None:
            return active_ids, people

        for person_id in active_ids:

            try:
                person = (
                    person_manager.get(
                        person_id
                    )
                )
            except Exception:
                person = None

            if person is None:
                continue

            activity = getattr(
                person,
                "current_activity",
                "unknown",
            )

            confidence = float(
                getattr(
                    person,
                    "activity_confidence",
                    0.0,
                )
            )

            total_frames = int(
                getattr(
                    person,
                    "total_frames",
                    0,
                )
            )

            people.append(
                {
                    "track_id": getattr(
                        person,
                        "track_id",
                        person_id,
                    ),

                    "activity": activity,

                    "confidence": confidence,

                    "frames": total_frames,
                }
            )

        return active_ids, people

    # ============================================================
    # LIVE METRICS
    # ============================================================

    def get_live_metrics(self):
        """
        Return current webcam analytics.

        These values are calculated from the SAME existing
        VideoProcessor used for uploaded-video analytics.
        """

        active_ids, people = (
            self._get_people_state()
        )

        # --------------------------------------------------------
        # Current activity distribution
        # --------------------------------------------------------

        current_activity_counts = {}

        confidence_values = []

        for person in people:

            activity = str(
                person.get(
                    "activity",
                    "unknown",
                )
            ).lower()

            confidence = float(
                person.get(
                    "confidence",
                    0.0,
                )
            )

            confidence_values.append(
                confidence
            )

            if activity == "unknown":
                continue

            current_activity_counts[
                activity
            ] = (
                current_activity_counts.get(
                    activity,
                    0,
                )
                + 1
            )

        # --------------------------------------------------------
        # Average confidence
        # --------------------------------------------------------

        if confidence_values:

            average_confidence = (
                sum(confidence_values)
                / len(confidence_values)
            )

        else:

            average_confidence = 0.0

        # --------------------------------------------------------
        # Fall alerts
        # --------------------------------------------------------

        fall_alerts = (
            self._get_fall_alerts()
        )

        # --------------------------------------------------------
        # FPS
        # --------------------------------------------------------

        fps = self._calculate_webcam_fps()

        return {
            "tracked_people": len(
                active_ids
            ),

            "active_ids": list(
                active_ids
            ),

            "people": people,

            "current_activity_counts":
                current_activity_counts,

            "average_confidence":
                average_confidence,

            "fall_alerts":
                fall_alerts,

            "fall_alert_count":
                len(fall_alerts),

            "fps": fps,
        }

    # ============================================================
    # WEBCAM FPS
    # ============================================================

    def _calculate_webcam_fps(self):
        """
        Calculate approximate real-time processing FPS.
        """

        now = time.perf_counter()

        self._webcam_timestamps.append(
            now
        )

        if len(
            self._webcam_timestamps
        ) < 2:
            return 0.0

        elapsed = (
            self._webcam_timestamps[-1]
            - self._webcam_timestamps[0]
        )

        if elapsed <= 0:
            return 0.0

        return (
            len(self._webcam_timestamps)
            - 1
        ) / elapsed

    # ============================================================
    # WEBCAM FRAME PROCESSING
    # ============================================================

    def process_frame(
        self,
        frame,
    ):
        """
        Process ONE webcam frame through the existing
        VideoProcessor.

        This is the method required by streamlit-webrtc.
        """

        if frame is None:
            return frame

        try:

            processed_frame = (
                self.processor.process_frame(
                    frame
                )
            )

            self._webcam_frame_count += 1

            metrics = (
                self.get_live_metrics()
            )

            return self._draw_webcam_metrics(
                processed_frame,
                metrics,
            )

        except Exception as exc:

            # Do not crash the webcam stream because
            # of one problematic frame.

            fallback = frame.copy()

            cv2.putText(
                fallback,
                "Processing error",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                fallback,
                str(exc)[:90],
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

            return fallback

    # ============================================================
    # WEBCAM METRIC OVERLAY
    # ============================================================

    def _draw_webcam_metrics(
        self,
        frame,
        metrics,
    ):
        """
        Draw live analytics directly onto the webcam frame.

        This means the user sees the metrics update in real time
        without requiring Streamlit page refreshes.
        """

        if frame is None:
            return frame

        output = frame.copy()

        height, width = output.shape[:2]

        # --------------------------------------------------------
        # Overlay dimensions
        # --------------------------------------------------------

        panel_width = min(
            430,
            max(300, width - 30),
        )

        panel_height = 175

        x1 = 15
        y1 = 15

        x2 = min(
            width - 15,
            x1 + panel_width,
        )

        y2 = min(
            height - 15,
            y1 + panel_height,
        )

        # --------------------------------------------------------
        # Background panel
        # --------------------------------------------------------

        overlay = output.copy()

        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (20, 28, 40),
            -1,
        )

        output = cv2.addWeighted(
            overlay,
            0.82,
            output,
            0.18,
            0,
        )

        # --------------------------------------------------------
        # Values
        # --------------------------------------------------------

        tracked_people = metrics.get(
            "tracked_people",
            0,
        )

        average_confidence = (
            metrics.get(
                "average_confidence",
                0.0,
            )
        )

        fall_alert_count = metrics.get(
            "fall_alert_count",
            0,
        )

        fps = metrics.get(
            "fps",
            0.0,
        )

        activities = metrics.get(
            "current_activity_counts",
            {},
        )

        activity_text = "None"

        if activities:

            activity_text = ", ".join(
                f"{activity.title()}: {count}"
                for activity, count
                in sorted(
                    activities.items()
                )
            )

        # --------------------------------------------------------
        # Text
        # --------------------------------------------------------

        text_lines = [
            (
                f"Tracked People: "
                f"{tracked_people}"
            ),

            (
                f"Activities: "
                f"{activity_text}"
            ),

            (
                f"Avg Confidence: "
                f"{average_confidence:.0%}"
            ),

            (
                f"Fall Alerts: "
                f"{fall_alert_count}"
            ),

            (
                f"FPS: "
                f"{fps:.1f}"
            ),
        ]

        y = y1 + 30

        for index, text in enumerate(
            text_lines
        ):

            font_scale = (
                0.62
                if index == 1
                else 0.65
            )

            cv2.putText(
                output,
                text,
                (x1 + 15, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            y += 28

        # --------------------------------------------------------
        # Safety indicator
        # --------------------------------------------------------

        if fall_alert_count > 0:

            cv2.rectangle(
                output,
                (x1, y2 + 8),
                (
                    min(
                        width - 15,
                        x1 + panel_width,
                    ),
                    min(
                        height - 15,
                        y2 + 55,
                    ),
                ),
                (0, 0, 220),
                -1,
            )

            cv2.putText(
                output,
                "FALL ALERT DETECTED",
                (x1 + 15, y2 + 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return output

    # ============================================================
    # VIDEO PROCESSING
    # ============================================================

    def process_video(
        self,
        input_path: str,
        output_path: str,
    ):
        """
        Process a complete uploaded video.

        The existing pose detection, tracking, activity
        recognition and fall detection pipeline is preserved.
        """

        cap = cv2.VideoCapture(
            input_path
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Could not open video: "
                f"{input_path}"
            )

        width = int(
            cap.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        height = int(
            cap.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        if fps <= 0:
            fps = 25.0

        output_path = str(
            Path(output_path)
        )

        fourcc = (
            cv2.VideoWriter_fourcc(
                *"mp4v"
            )
        )

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height),
        )

        if not writer.isOpened():

            cap.release()

            raise RuntimeError(
                "Could not create output video."
            )

        frame_count = 0

        try:

            while True:

                ret, frame = (
                    cap.read()
                )

                if not ret:
                    break

                processed_frame = (
                    self.processor
                    .process_frame(
                        frame
                    )
                )

                writer.write(
                    processed_frame
                )

                frame_count += 1

        finally:

            cap.release()
            writer.release()

        # ========================================================
        # REAL ANALYTICS
        # ========================================================

        active_ids, people = (
            self._get_people_state()
        )

        try:

            activity_summary = (
                self.processor
                .get_activity_summary()
            )

        except Exception:

            activity_summary = {}

        # --------------------------------------------------------
        # Activity types
        # --------------------------------------------------------

        activity_types = set()

        confidence_values = []

        for person in people:

            activity = person.get(
                "activity",
                "unknown",
            )

            if activity != "unknown":

                activity_types.add(
                    activity
                )

            confidence_values.append(
                float(
                    person.get(
                        "confidence",
                        0.0,
                    )
                )
            )

        if confidence_values:

            average_confidence = (
                sum(confidence_values)
                / len(confidence_values)
            )

        else:

            average_confidence = 0.0

        # --------------------------------------------------------
        # Fall alerts
        # --------------------------------------------------------

        fall_alerts = (
            self._get_fall_alerts()
        )

        # --------------------------------------------------------
        # Browser conversion
        # --------------------------------------------------------

        browser_output_path = (
            self._convert_to_browser_video(
                output_path
            )
        )

        # ========================================================
        # RESULT
        # ========================================================

        return {

            # ----------------------------------------------------
            # VIDEO
            # ----------------------------------------------------

            "output_path":
                browser_output_path,

            "original_output_path":
                output_path,

            "browser_output_path":
                browser_output_path,

            "frames_processed":
                frame_count,

            "width":
                width,

            "height":
                height,

            "fps":
                fps,

            # ----------------------------------------------------
            # TRACKING
            # ----------------------------------------------------

            "people_count":
                len(active_ids),

            "people_detected":
                len(active_ids),

            "active_ids":
                list(active_ids),

            "people":
                people,

            # ----------------------------------------------------
            # ACTIVITIES
            # ----------------------------------------------------

            "activity_types":
                sorted(activity_types),

            "activity_count":
                len(activity_types),

            "activity_counts":
                activity_summary,

            "activity_summary":
                activity_summary,

            # ----------------------------------------------------
            # CONFIDENCE
            # ----------------------------------------------------

            "average_confidence":
                average_confidence,

            # ----------------------------------------------------
            # SAFETY
            # ----------------------------------------------------

            "fall_alerts":
                fall_alerts,

            "fall_alert_count":
                len(fall_alerts),
        }

    # ============================================================
    # FFMPEG CONVERSION
    # ============================================================

    def _convert_to_browser_video(
        self,
        input_path: str,
    ) -> str:
        """
        Convert OpenCV mp4v output into browser-compatible
        H.264 MP4.
        """

        input_path = Path(
            input_path
        )

        output_path = (
            input_path.with_name(
                input_path.stem
                + "_browser.mp4"
            )
        )

        ffmpeg = (
            imageio_ffmpeg
            .get_ffmpeg_exe()
        )

        command = [
            ffmpeg,

            "-y",

            "-i",
            str(input_path),

            "-c:v",
            "libx264",

            "-preset",
            "fast",

            "-crf",
            "23",

            "-pix_fmt",
            "yuv420p",

            "-movflags",
            "+faststart",

            str(output_path),
        ]

        try:

            subprocess.run(
                command,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

        except subprocess.CalledProcessError as exc:

            error_text = (
                exc.stderr.decode(
                    errors="ignore"
                )
                if exc.stderr
                else "Unknown FFmpeg error."
            )

            raise RuntimeError(
                "FFmpeg browser-video conversion "
                f"failed:\n{error_text[-1500:]}"
            ) from exc

        if not output_path.exists():

            raise RuntimeError(
                "FFmpeg completed but the "
                "browser-compatible video was not created."
            )

        return str(
            output_path
        )