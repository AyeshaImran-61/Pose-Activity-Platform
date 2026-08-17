import tempfile
import time
from collections import Counter, deque
from pathlib import Path

import av
import cv2
import pandas as pd
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from app.dashboard.config import (
    APP_TITLE,
    APP_SUBTITLE,
    PAGE_ICON,
    LAYOUT,
)
from app.dashboard.video_service import DashboardVideoService
from app.vision.video_processor import VideoProcessor


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=PAGE_ICON,
    layout=LAYOUT,
    initial_sidebar_state="expanded",
)


# ============================================================
# SESSION STATE
# ============================================================

if "dashboard_service" not in st.session_state:
    st.session_state.dashboard_service = DashboardVideoService()

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "last_video_result" not in st.session_state:
    st.session_state.last_video_result = None


# ============================================================
# GLOBAL CSS
# ============================================================

st.markdown(
    """<style>
    .stApp {
        background-color: #f4f7fb;
        color: #172033;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e3e8ef;
    }

    section[data-testid="stSidebar"] * {
        color: #263247;
    }

    .platform-header {
        background-color: #ffffff;
        border: 1px solid #e3e8ef;
        border-radius: 14px;
        padding: 22px 26px;
        margin-bottom: 26px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 2px 8px rgba(30, 50, 80, 0.04);
    }

    .platform-title {
        font-size: 28px;
        font-weight: 750;
        color: #172033;
        margin: 0;
    }

    .platform-subtitle {
        font-size: 14px;
        color: #718096;
        margin-top: 5px;
    }

    .live-status {
        background-color: #e9f8ef;
        color: #16834b;
        padding: 9px 16px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 700;
        border: 1px solid #ccefd9;
    }

    .section-title {
        font-size: 20px;
        font-weight: 700;
        color: #172033;
        margin-top: 28px;
        margin-bottom: 14px;
    }

    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e3e8ef;
        border-radius: 14px;
        padding: 20px;
        min-height: 125px;
        box-shadow: 0 2px 8px rgba(30, 50, 80, 0.04);
    }

    .metric-title {
        color: #718096;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }

    .metric-value {
        color: #172033;
        font-size: 32px;
        font-weight: 750;
        margin-top: 8px;
    }

    .metric-description {
        color: #8a96a8;
        font-size: 12px;
        margin-top: 5px;
    }

    .video-panel {
        background-color: #ffffff;
        border: 1px solid #e3e8ef;
        border-radius: 14px;
        min-height: 430px;
        display: flex;
        justify-content: center;
        align-items: center;
        color: #718096;
        font-size: 15px;
        box-shadow: 0 2px 8px rgba(30, 50, 80, 0.04);
    }

    .person-card {
        background-color: #ffffff;
        border: 1px solid #e3e8ef;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 2px 7px rgba(30, 50, 80, 0.035);
    }

    .person-id {
        color: #263247;
        font-size: 14px;
        font-weight: 700;
    }

    .person-activity {
        color: #2563eb;
        font-size: 19px;
        font-weight: 750;
        margin-top: 8px;
    }

    .person-confidence {
        color: #718096;
        font-size: 12px;
        margin-top: 4px;
    }

    .sidebar-brand {
        font-size: 22px;
        font-weight: 750;
        color: #172033;
        margin-bottom: 3px;
    }

    .sidebar-subtitle {
        font-size: 12px;
        color: #8a96a8;
        margin-bottom: 26px;
    }

    .sidebar-heading {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.8px;
        color: #8a96a8;
        margin-bottom: 8px;
    }

    .webcam-info {
        background-color: #ffffff;
        border: 1px solid #e3e8ef;
        border-radius: 14px;
        padding: 18px;
        margin-top: 18px;
        box-shadow: 0 2px 8px rgba(30, 50, 80, 0.04);
    }

    .footer {
        text-align: center;
        color: #9aa5b5;
        font-size: 11px;
        margin-top: 42px;
        padding-bottom: 20px;
    }
    </style>""",
    unsafe_allow_html=True,
)


# ============================================================
# HTML HELPER (Uses native st.html to prevent markdown code card parsing)
# ============================================================

def render_html(html_str: str):
    st.html(html_str)


# ============================================================
# HEADER
# ============================================================

def render_header():
    render_html(
        f"""
        <div class="platform-header">
            <div>
                <div class="platform-title">
                    {APP_TITLE}
                </div>
                <div class="platform-subtitle">
                    {APP_SUBTITLE}
                </div>
            </div>
            <div class="live-status">
                ● SYSTEM LIVE
            </div>
        </div>
        """
    )


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar():

    with st.sidebar:

        render_html(
            """
            <div class="sidebar-brand">
                🧠 PoseVision
            </div>
            <div class="sidebar-subtitle">
                Computer Vision Platform
            </div>
            """
        )

        render_html(
            '<div class="sidebar-heading">NAVIGATION</div>'
        )

        selected_page = st.radio(
            "Navigation",
            [
                "Overview",
                "Webcam Stream",
                "Video Analytics",
                "Analytics",
                "Alerts",
                "History",
            ],
            label_visibility="collapsed",
        )

        st.divider()

        render_html(
            '<div class="sidebar-heading">SYSTEM</div>'
        )

        st.success("Vision Engine Online")

        st.caption(
            "YOLO Pose • Tracking • Activity Recognition"
        )

        return selected_page


# ============================================================
# WEBCAM PROCESSOR
# ============================================================

class PoseWebcamProcessor(VideoProcessorBase):

    def __init__(self):

        self.processor = VideoProcessor(
            model_path="yolo11n-pose.pt"
        )

        self.frame_times = deque(maxlen=30)

        self.last_fps = 0.0
        self.last_people = 0
        self.last_activity_counts = {}
        self.last_confidence = 0.0
        self.last_fall_alerts = []

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:

        start_time = time.perf_counter()

        image = frame.to_ndarray(
            format="bgr24"
        )

        try:

            processed = self.processor.process_frame(
                image
            )

            # --------------------------------------------
            # TRACKED PEOPLE
            # --------------------------------------------

            active_ids = (
                self.processor.get_active_ids()
            )

            self.last_people = len(active_ids)

            # --------------------------------------------
            # ACTIVITY
            # --------------------------------------------

            summary = (
                self.processor.get_activity_summary()
            )

            activity_counter = Counter()
            confidence_values = []

            for person_data in summary.values():

                if not isinstance(
                    person_data,
                    dict,
                ):
                    continue

                activity = str(
                    person_data.get(
                        "latest_activity",
                        "unknown",
                    )
                )

                confidence = float(
                    person_data.get(
                        "latest_confidence",
                        0.0,
                    )
                )

                if activity.lower() != "unknown":

                    activity_counter[
                        activity
                    ] += 1

                confidence_values.append(
                    confidence
                )

            self.last_activity_counts = dict(
                activity_counter
            )

            if confidence_values:

                self.last_confidence = (
                    sum(confidence_values)
                    / len(confidence_values)
                )

            else:

                self.last_confidence = 0.0

            # --------------------------------------------
            # FALL DETECTION
            # --------------------------------------------

            if hasattr(
                self.processor,
                "get_fall_alerts",
            ):

                raw_alerts = (
                    self.processor.get_fall_alerts()
                )

            elif hasattr(
                self.processor.activity_processor,
                "get_active_alerts",
            ):

                raw_alerts = (
                    self.processor
                    .activity_processor
                    .get_active_alerts()
                )

            else:

                raw_alerts = []

            self.last_fall_alerts = (
                raw_alerts or []
            )

            # --------------------------------------------
            # FPS
            # --------------------------------------------

            elapsed = (
                time.perf_counter()
                - start_time
            )

            if elapsed > 0:

                current_fps = (
                    1.0 / elapsed
                )

            else:

                current_fps = 0.0

            self.frame_times.append(
                current_fps
            )

            if self.frame_times:

                self.last_fps = (
                    sum(self.frame_times)
                    / len(self.frame_times)
                )

            # --------------------------------------------
            # DRAW METRICS
            # --------------------------------------------

            processed = self._draw_metrics(
                processed
            )

            return av.VideoFrame.from_ndarray(
                processed,
                format="bgr24",
            )

        except Exception:

            cv2.putText(
                image,
                "Processing error",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

            return av.VideoFrame.from_ndarray(
                image,
                format="bgr24",
            )

    def _draw_metrics(self, frame):

        overlay = frame.copy()

        height, width = frame.shape[:2]

        panel_width = min(
            450,
            max(250, width - 20),
        )

        panel_height = min(
            250,
            max(220, height - 20),
        )

        cv2.rectangle(
            overlay,
            (10, 10),
            (
                panel_width,
                panel_height,
            ),
            (20, 30, 45),
            -1,
        )

        frame = cv2.addWeighted(
            overlay,
            0.72,
            frame,
            0.28,
            0,
        )

        cv2.putText(
            frame,
            "POSEVISION LIVE",
            (25, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Tracked People: {self.last_people}",
            (25, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        activity_text = "Activities: "

        if self.last_activity_counts:

            activity_parts = []

            for activity, count in (
                self.last_activity_counts.items()
            ):

                activity_parts.append(
                    f"{activity} {count}"
                )

            activity_text += ", ".join(
                activity_parts
            )

        else:

            activity_text += "None"

        cv2.putText(
            frame,
            activity_text[:55],
            (25, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Avg Confidence: {self.last_confidence:.0%}",
            (25, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        fall_count = len(
            self.last_fall_alerts
        )

        if fall_count > 0:
            alert_color = (0, 0, 255)
        else:
            alert_color = (100, 255, 100)

        cv2.putText(
            frame,
            f"Fall Alerts: {fall_count}",
            (25, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            alert_color,
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"FPS: {self.last_fps:.1f}",
            (25, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return frame


# ============================================================
# OVERVIEW PAGE
# ============================================================

def render_overview():

    render_html(
        '<div class="section-title">System Overview</div>'
    )

    analysis = (
        st.session_state.analysis_result
    )

    if analysis is None:

        people_detected = 0
        activity_types = set()
        fall_alerts = 0
        average_confidence = 0.0
        activity_summary = {}

    else:

        people_detected = int(
            analysis.get(
                "people_detected",
                0,
            )
        )

        fall_alerts = int(
            analysis.get(
                "fall_alert_count",
                0,
            )
        )

        average_confidence = float(
            analysis.get(
                "average_confidence",
                0.0,
            )
        )

        activity_summary = analysis.get(
            "activity_summary",
            {},
        )

        activity_types = set()

        for person in activity_summary.values():

            if not isinstance(
                person,
                dict,
            ):
                continue

            activity = str(
                person.get(
                    "latest_activity",
                    "unknown",
                )
            )

            if activity.lower() != "unknown":

                activity_types.add(
                    activity
                )

    # --------------------------------------------------------
    # METRIC CARDS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        render_html(
            f"""
            <div class="metric-card">
                <div class="metric-title">Tracked People</div>
                <div class="metric-value">{people_detected:02d}</div>
                <div class="metric-description">Active tracking IDs</div>
            </div>
            """
        )

    with col2:

        render_html(
            f"""
            <div class="metric-card">
                <div class="metric-title">Activities</div>
                <div class="metric-value">{len(activity_types):02d}</div>
                <div class="metric-description">Detected activity types</div>
            </div>
            """
        )

    with col3:

        render_html(
            f"""
            <div class="metric-card">
                <div class="metric-title">Fall Alerts</div>
                <div class="metric-value">{fall_alerts:02d}</div>
                <div class="metric-description">Current analysis</div>
            </div>
            """
        )

    with col4:

        render_html(
            f"""
            <div class="metric-card">
                <div class="metric-title">Avg. Confidence</div>
                <div class="metric-value">{average_confidence:.0%}</div>
                <div class="metric-description">Activity predictions</div>
            </div>
            """
        )

    # --------------------------------------------------------
    # VIDEO
    # --------------------------------------------------------

    render_html(
        '<div class="section-title">Processed Video</div>'
    )

    video_col, people_col = st.columns(
        [2.2, 1]
    )

    with video_col:

        output_path = (
            analysis.get("output_path")
            if analysis
            else None
        )

        if (
            output_path
            and Path(output_path).exists()
        ):

            with open(
                output_path,
                "rb",
            ) as video_file:

                video_bytes = (
                    video_file.read()
                )

            st.video(
                video_bytes,
                format="video/mp4",
            )

        else:

            render_html(
                """
                <div class="video-panel">
                    <div style="text-align:center;">
                        <div style="font-size:42px;">🎥</div>
                        <strong>Processed Video</strong>
                        <br>
                        <span style="font-size:12px;">Process a video in Video Analytics first.</span>
                    </div>
                </div>
                """
            )

    # --------------------------------------------------------
    # TRACKED PEOPLE
    # --------------------------------------------------------

    with people_col:

        render_html(
            """
            <div class="section-title" style="margin-top:0;">
                Tracked People
            </div>
            """
        )

        if activity_summary:

            for person_id, data in (
                activity_summary.items()
            ):

                if not isinstance(
                    data,
                    dict,
                ):
                    continue

                activity = str(
                    data.get(
                        "latest_activity",
                        "UNKNOWN",
                    )
                ).upper()

                confidence = float(
                    data.get(
                        "latest_confidence",
                        0.0,
                    )
                )

                observations = data.get(
                    "total_observations",
                    0,
                )

                render_html(
                    f"""
                    <div class="person-card">
                        <div class="person-id">PERSON {person_id}</div>
                        <div class="person-activity">{activity}</div>
                        <div class="person-confidence">
                            Confidence: {confidence:.0%}
                            <br>
                            Observations: {observations}
                        </div>
                    </div>
                    """
                )

        else:

            st.info(
                "No active tracked individuals."
            )


# ============================================================
# WEBCAM PAGE
# ============================================================

def render_webcam():

    render_html(
        '<div class="section-title">Live Webcam Analytics</div>'
    )

    st.write(
        "Run real-time pose detection, "
        "multi-person tracking, activity recognition "
        "and fall detection."
    )

    st.info(
        "Click START below to enable the camera. "
        "Live metrics are displayed directly on the video."
    )

    try:

        ctx = webrtc_streamer(
            key="pose-webcam",
            video_processor_factory=PoseWebcamProcessor,
            media_stream_constraints={
                "video": True,
                "audio": False,
            },
            rtc_configuration={
                "iceServers": [
                    {
                        "urls": [
                            "stun:stun.l.google.com:19302"
                        ]
                    }
                ]
            },
        )

        render_html(
            """
            <div class="webcam-info">
                <strong>Webcam Analytics</strong>
                <br><br>
                The live camera uses the existing computer vision pipeline.
                <br><br>
                • YOLO Pose Detection<br>
                • Multi-Person Tracking<br>
                • Activity Recognition<br>
                • Fall Detection<br>
                • Tracked People<br>
                • Average Confidence<br>
                • Processing FPS
            </div>
            """
        )

        if (
            ctx is not None
            and ctx.state.playing
        ):

            st.success(
                "Webcam is running."
            )

        else:

            st.caption(
                "Click START above to enable your camera."
            )

    except Exception as exc:

        st.error(
            "Unable to start the webcam."
        )

        st.caption(
            f"Details: {exc}"
        )

        st.info(
            "Check browser camera permission "
            "and make sure another application "
            "is not exclusively using the camera."
        )


# ============================================================
# VIDEO ANALYTICS PAGE
# ============================================================

def render_video_analytics():

    render_html(
        '<div class="section-title">Video Analytics</div>'
    )

    st.write(
        "Upload a video to run the complete "
        "pose detection, tracking and activity "
        "recognition pipeline."
    )

    uploaded_file = st.file_uploader(
        "Upload Video",
        type=[
            "mp4",
            "avi",
            "mov",
            "mkv",
        ],
        key="video_upload",
    )

    if uploaded_file is None:

        st.info(
            "Upload a video to begin analysis."
        )

        return

    st.success(
        f"Video loaded: {uploaded_file.name}"
    )

    process_button = st.button(
        "▶ Process Video",
        type="primary",
        key="process_video_button",
    )

    if not process_button:
        return

    result = None

    try:

        with st.spinner(
            "Running pose detection, "
            "tracking and activity recognition..."
        ):

            input_file = (
                tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(
                        uploaded_file.name
                    ).suffix,
                )
            )

            input_file.write(
                uploaded_file.getbuffer()
            )

            input_file.close()

            output_file = (
                tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4",
                )
            )

            output_path = (
                output_file.name
            )

            output_file.close()

            service = (
                st.session_state
                .dashboard_service
            )

            if hasattr(
                service,
                "reset_trackers",
            ):

                service.reset_trackers()

            result = service.process_video(
                input_path=input_file.name,
                output_path=output_path,
            )

            st.session_state.analysis_result = (
                result
            )

            st.session_state.last_video_result = (
                result
            )

        st.success(
            "Video processing completed."
        )

    except Exception as exc:

        st.error(
            "Video processing failed."
        )

        st.exception(exc)

        return

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Frames Processed",
            result.get(
                "frames_processed",
                0,
            ),
        )

    with col2:

        width = result.get(
            "width",
            0,
        )

        height = result.get(
            "height",
            0,
        )

        st.metric(
            "Resolution",
            f"{width} × {height}",
        )

    with col3:

        st.metric(
            "FPS",
            f"{result.get('fps', 0):.1f}",
        )

    with col4:

        st.metric(
            "Status",
            "Completed",
        )

    render_html(
        '<div class="section-title">Processed Video</div>'
    )

    output_path = result.get(
        "output_path"
    )

    if (
        output_path
        and Path(output_path).exists()
    ):

        with open(
            output_path,
            "rb",
        ) as video_file:

            video_bytes = (
                video_file.read()
            )

        st.video(
            video_bytes,
            format="video/mp4",
        )

        st.download_button(
            "Download Processed Video",
            data=video_bytes,
            file_name="pose_activity_result.mp4",
            mime="video/mp4",
        )

    else:

        st.error(
            "Browser-compatible video file "
            "was not created."
        )


# ============================================================
# ANALYTICS PAGE
# ============================================================

def render_analytics():

    render_html(
        '<div class="section-title">Activity Analytics</div>'
    )

    st.write(
        "Activity statistics generated from "
        "the latest processed video."
    )

    result = (
        st.session_state.analysis_result
    )

    if result is None:

        st.info(
            "No video has been processed yet. "
            "Go to Video Analytics and process a video first."
        )

        return

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "People Detected",
            result.get(
                "people_detected",
                0,
            ),
        )

    with col2:

        st.metric(
            "Frames Processed",
            result.get(
                "frames_processed",
                0,
            ),
        )

    with col3:

        st.metric(
            "Average Confidence",
            f"{result.get('average_confidence', 0):.0%}",
        )

    with col4:

        st.metric(
            "Fall Alerts",
            result.get(
                "fall_alert_count",
                0,
            ),
        )

    render_html(
        '<div class="section-title">Tracked People</div>'
    )

    activity_summary = result.get(
        "activity_summary",
        {},
    )

    if not activity_summary:

        st.info(
            "No activity data was generated."
        )

    else:

        for person_id, data in (
            activity_summary.items()
        ):

            if not isinstance(
                data,
                dict,
            ):
                continue

            person_col1, person_col2, person_col3 = (
                st.columns([1, 2, 1])
            )

            with person_col1:

                st.markdown(
                    f"### Person {person_id}"
                )

                st.caption(
                    "Observations: "
                    + str(
                        data.get(
                            "total_observations",
                            0,
                        )
                    )
                )

            with person_col2:

                activity = str(
                    data.get(
                        "latest_activity",
                        "unknown",
                    )
                )

                st.markdown(
                    f"**Latest Activity:** "
                    f"`{activity.upper()}`"
                )

                counts = data.get(
                    "activity_counts",
                    {},
                )

                if counts:

                    counts_df = pd.DataFrame(
                        {
                            "Activity": list(
                                counts.keys()
                            ),
                            "Count": list(
                                counts.values()
                            ),
                        }
                    )

                    st.bar_chart(
                        counts_df.set_index(
                            "Activity"
                        )
                    )

            with person_col3:

                confidence = float(
                    data.get(
                        "latest_confidence",
                        0.0,
                    )
                )

                st.metric(
                    "Confidence",
                    f"{confidence:.0%}",
                )

            st.divider()

    # --------------------------------------------------------
    # VIDEO
    # --------------------------------------------------------

    render_html(
        '<div class="section-title">Processed Video</div>'
    )

    output_path = result.get(
        "output_path"
    )

    if (
        output_path
        and Path(output_path).exists()
    ):

        with open(
            output_path,
            "rb",
        ) as video_file:

            video_bytes = (
                video_file.read()
            )

        st.video(
            video_bytes,
            format="video/mp4",
        )

        st.download_button(
            "Download Analytics Video",
            data=video_bytes,
            file_name="pose_activity_analytics.mp4",
            mime="video/mp4",
        )

    else:

        st.warning(
            "Processed video file is no longer available."
        )


# ============================================================
# ALERTS PAGE
# ============================================================

def render_alerts():

    render_html(
        '<div class="section-title">Safety Alerts</div>'
    )

    st.write(
        "Fall detection alerts generated "
        "from the latest processed video."
    )

    result = (
        st.session_state.analysis_result
    )

    if result is None:

        st.info(
            "No video has been processed yet. "
            "Go to Video Analytics and process a video first."
        )

        return

    fall_alerts = result.get(
        "fall_alerts",
        [],
    )

    fall_count = result.get(
        "fall_alert_count",
        len(fall_alerts),
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Fall Alerts",
            fall_count,
        )

    with col2:

        st.metric(
            "People Detected",
            result.get(
                "people_detected",
                0,
            ),
        )

    with col3:

        st.metric(
            "Frames Analyzed",
            result.get(
                "frames_processed",
                0,
            ),
        )

    render_html(
        '<div class="section-title">Alert Results</div>'
    )

    if not fall_alerts:

        st.success(
            "✓ No fall events detected."
        )

        st.caption(
            "The processed video did not contain "
            "a fall event above the detection threshold."
        )

    else:

        st.error(
            f"🚨 {fall_count} fall event(s) detected."
        )

        for index, alert in enumerate(
            fall_alerts,
            start=1,
        ):

            if not isinstance(
                alert,
                dict,
            ):
                continue

            person_id = alert.get(
                "person_id",
                "Unknown",
            )

            confidence = float(
                alert.get(
                    "confidence",
                    0.0,
                )
            )

            frame_number = alert.get(
                "frame",
                0,
            )

            st.error(
                f"🚨 FALL DETECTED — ALERT {index}\n\n"
                f"Person ID: {person_id}\n\n"
                f"Confidence: {confidence:.0%}\n\n"
                f"Frame: {frame_number}"
            )

    # --------------------------------------------------------
    # VIDEO
    # --------------------------------------------------------

    render_html(
        '<div class="section-title">Analyzed Video</div>'
    )

    output_path = result.get(
        "output_path"
    )

    if (
        output_path
        and Path(output_path).exists()
    ):

        with open(
            output_path,
            "rb",
        ) as video_file:

            video_bytes = (
                video_file.read()
            )

        st.video(
            video_bytes,
            format="video/mp4",
        )

        st.download_button(
            "Download Safety Analysis",
            data=video_bytes,
            file_name="pose_activity_safety_analysis.mp4",
            mime="video/mp4",
        )

    else:

        st.warning(
            "Processed video file is no longer available."
        )


# ============================================================
# HISTORY PAGE
# ============================================================

def render_history():

    render_html(
        '<div class="section-title">Activity History</div>'
    )

    st.write(
        "Review activity observations recorded "
        "during the latest video analysis session."
    )

    result = (
        st.session_state.analysis_result
    )

    if result is None:

        st.info(
            "No activity history available yet. "
            "Go to Video Analytics and process a video first."
        )

        return

    summary = result.get(
        "activity_summary",
        {},
    )

    if not summary:

        st.info(
            "No activity history was generated."
        )

        return

    total_people = len(summary)

    total_observations = sum(
        int(
            person.get(
                "total_observations",
                0,
            )
        )
        for person in summary.values()
        if isinstance(person, dict)
    )

    activity_totals = {}
    confidence_values = []

    for person in summary.values():

        if not isinstance(
            person,
            dict,
        ):
            continue

        confidence_values.append(
            float(
                person.get(
                    "latest_confidence",
                    0.0,
                )
            )
        )

        counts = person.get(
            "activity_counts",
            {},
        )

        if not isinstance(
            counts,
            dict,
        ):
            continue

        for activity, count in (
            counts.items()
        ):

            activity_totals[activity] = (
                activity_totals.get(
                    activity,
                    0,
                )
                + int(count)
            )

    if confidence_values:

        average_confidence = (
            sum(confidence_values)
            / len(confidence_values)
        )

    else:

        average_confidence = 0.0

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Tracked People",
            total_people,
        )

    with col2:

        st.metric(
            "Total Observations",
            total_observations,
        )

    with col3:

        st.metric(
            "Avg. Confidence",
            f"{average_confidence:.0%}",
        )

    render_html(
        '<div class="section-title">Activity Distribution</div>'
    )

    if activity_totals:

        activity_df = pd.DataFrame(
            {
                "Activity": list(
                    activity_totals.keys()
                ),
                "Observations": list(
                    activity_totals.values()
                ),
            }
        )

        st.bar_chart(
            activity_df.set_index(
                "Activity"
            )
        )

    else:

        st.info(
            "No activity distribution available."
        )

    render_html(
        '<div class="section-title">Tracked People History</div>'
    )

    for person_id, person in (
        summary.items()
    ):

        if not isinstance(
            person,
            dict,
        ):
            continue

        with st.expander(
            f"Person {person_id}"
        ):

            col1, col2, col3 = st.columns(3)

            with col1:

                latest_activity = str(
                    person.get(
                        "latest_activity",
                        "unknown",
                    )
                ).upper()

                st.metric(
                    "Latest Activity",
                    latest_activity,
                )

            with col2:

                confidence = float(
                    person.get(
                        "latest_confidence",
                        0.0,
                    )
                )

                st.metric(
                    "Confidence",
                    f"{confidence:.0%}",
                )

            with col3:

                st.metric(
                    "Observations",
                    person.get(
                        "total_observations",
                        0,
                    ),
                )

            st.markdown(
                "#### Activity Counts"
            )

            counts = person.get(
                "activity_counts",
                {},
            )

            if counts:

                counts_df = pd.DataFrame(
                    {
                        "Activity": list(
                            counts.keys()
                        ),
                        "Count": list(
                            counts.values()
                        ),
                    }
                )

                st.bar_chart(
                    counts_df.set_index(
                        "Activity"
                    )
                )

            else:

                st.caption(
                    "No activity counts recorded."
                )


# ============================================================
# MAIN APPLICATION ROUTER
# ============================================================

page = render_sidebar()

render_header()


# ============================================================
# PAGE ROUTER
# ============================================================

if page == "Overview":

    render_overview()

elif page == "Webcam Stream":

    render_webcam()

elif page == "Video Analytics":

    render_video_analytics()

elif page == "Analytics":

    render_analytics()

elif page == "Alerts":

    render_alerts()

elif page == "History":

    render_history()


# ============================================================
# FOOTER
# ============================================================

render_html(
    """
    <div class="footer">
        Pose Activity Platform •
        Real-Time Computer Vision •
        YOLO Pose •
        Multi-Person Tracking •
        Activity Analytics
    </div>
    """
)