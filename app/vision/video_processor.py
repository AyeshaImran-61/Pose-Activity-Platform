import cv2
import numpy as np

from app.vision.pose_estimator import PoseEstimator
from app.vision.activity_processor import ActivityProcessor
from app.analytics.activity_history import ActivityHistory


class VideoProcessor:
    """
    Real-time video processing pipeline.

    Flow:

        Video
          ↓
        YOLO Pose + Tracking
          ↓
        Person ID
          ↓
        Pose normalization
          ↓
        ActivityProcessor
          ↓
        ActivityHistory
          ↓
        Annotated frame
    """

    # COCO 17-keypoint skeleton connections
    SKELETON = [
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 4),
        (5, 6),
        (5, 7),
        (7, 9),
        (6, 8),
        (8, 10),
        (5, 11),
        (6, 12),
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
    ]

    def __init__(
        self,
        model_path: str = "yolo11n-pose.pt",
    ):

        self.estimator = PoseEstimator(
            model_path=model_path
        )

        self.activity_processor = ActivityProcessor(
            sequence_length=30
        )
        self.frame_count = 0
        self.process_every = 2
        self.last_processed_frame = None
        self.fall_alerts = []

        # Stores activity information from the actual processed video.
        self.activity_history = ActivityHistory()

    def process_frame(
        self,
        frame: np.ndarray,
    ) -> np.ndarray:
        """
        Process one video frame and return an annotated frame.

        Pipeline:
            Frame
              ↓
            YOLO Pose + Tracking
              ↓
            Person ID
              ↓
            Pose normalization
              ↓
            Activity recognition
              ↓
            Activity history
              ↓
            Bounding boxes + skeleton
        """

        self.frame_count += 1

        # ---------------------------------------------------------
        # FAST PROCESSING
        # ---------------------------------------------------------
        # Process every Nth frame and reuse the previous annotated
        # frame for intermediate frames.
        if (
            self.frame_count % self.process_every != 0
            and self.last_processed_frame is not None
        ):
            return self.last_processed_frame

        # ---------------------------------------------------------
        # YOLO POSE + TRACKING
        # ---------------------------------------------------------

        results = self.estimator.track(
            frame,
            persist=True,
        )

        if not results:
            self.last_processed_frame = frame.copy()
            return self.last_processed_frame

        result = results[0]

        if (
            result.boxes is None
            or result.keypoints is None
        ):
            self.last_processed_frame = frame.copy()
            return self.last_processed_frame

        boxes = result.boxes
        keypoints = result.keypoints

        # ---------------------------------------------------------
        # TRACKING IDS
        # ---------------------------------------------------------

        if boxes.id is not None:
            track_ids = (
                boxes.id
                .int()
                .cpu()
                .tolist()
            )
        else:
            track_ids = list(
                range(
                    len(boxes)
                )
            )

        # ---------------------------------------------------------
        # FRAME DIMENSIONS
        # ---------------------------------------------------------

        frame_height, frame_width = frame.shape[:2]

        # ---------------------------------------------------------
        # DYNAMIC ANNOTATION SIZE
        # ---------------------------------------------------------

        annotation_scale = max(
            min(frame_width, frame_height) / 720.0,
            1.0,
        )

        box_thickness = max(
            int(8 * annotation_scale),
            6,
        )

        keypoint_radius = max(
            int(8 * annotation_scale),
            6,
        )

        skeleton_thickness = max(
            int(6 * annotation_scale),
            5,
        )

        text_thickness = max(
            int(4 * annotation_scale),
            3,
        )

        font_scale = max(
            1.5 * annotation_scale,
            1.5,
        )

        # ---------------------------------------------------------
        # PROCESS EACH PERSON
        # ---------------------------------------------------------

        for index, track_id in enumerate(track_ids):

            if index >= len(keypoints.xy):
                continue

            # -----------------------------------------------------
            # KEYPOINTS
            # -----------------------------------------------------

            points = (
                keypoints.xy[index]
                .cpu()
                .numpy()
            )

            confidence = None

            if keypoints.conf is not None:
                confidence = (
                    keypoints.conf[index]
                    .cpu()
                    .numpy()
                )

            # -----------------------------------------------------
            # NORMALIZE POSE
            # -----------------------------------------------------

            pose = self.estimator.normalize_pose(
                points,
                confidence,
            )

            # -----------------------------------------------------
            # ACTIVITY PROCESSING
            # -----------------------------------------------------

            activity_result = (
                self.activity_processor
                .process_person(
                    track_id=int(track_id),
                    pose=pose,
                )
            )

            if activity_result is None:
                activity_result = {
                    "track_id": int(track_id),
                    "activity": "unknown",
                    "confidence": 0.0,
                    "frames": 0,
                }

            # -----------------------------------------------------
            # ACTIVITY INFORMATION
            # -----------------------------------------------------

            activity = activity_result.get(
                "activity",
                "unknown",
            )

            confidence_value = activity_result.get(
                "confidence",
                0.0,
            )
            
            fall_detected = activity_result.get(
              "fall_detected",
                False,
            )

            fall_confidence = activity_result.get(
              "fall_confidence",
               0.0,
            )

            if fall_detected:

                self.fall_alerts.append(
            {
            "person_id": int(track_id),
            "confidence": float(
                fall_confidence
            ),
            "frame": self.frame_count,
             }
    )
            # -----------------------------------------------------
            # SAVE ACTIVITY HISTORY
            # -----------------------------------------------------

            self.activity_history.update(
                person_id=int(track_id),
                activity=activity,
                confidence=float(
                    confidence_value
                ),
            )

            # -----------------------------------------------------
            # BOUNDING BOX
            # -----------------------------------------------------

            box = (
                boxes.xyxy[index]
                .cpu()
                .numpy()
                .astype(int)
            )

            x1, y1, x2, y2 = box

            x1 = max(0, x1)
            y1 = max(0, y1)

            x2 = min(
                frame_width - 1,
                x2,
            )

            y2 = min(
                frame_height - 1,
                y2,
            )

            # -----------------------------------------------------
            # DRAW BOUNDING BOX
            # -----------------------------------------------------

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                box_thickness,
            )

            # -----------------------------------------------------
            # PERSON LABEL
            # -----------------------------------------------------

            label = (
                f"PERSON {track_id}  |  "
                f"{activity.upper()}  |  "
                f"{confidence_value:.0%}"
            )

            font = cv2.FONT_HERSHEY_SIMPLEX

            (
                text_width,
                text_height,
            ), baseline = cv2.getTextSize(
                label,
                font,
                font_scale,
                text_thickness,
            )

            padding = max(
                int(12 * annotation_scale),
                10,
            )

            label_x1 = x1

            label_y2 = max(
                y1,
                text_height
                + baseline
                + padding * 2,
            )

            label_y1 = (
                label_y2
                - text_height
                - baseline
                - padding * 2
            )

            label_x2 = min(
                label_x1
                + text_width
                + padding * 2,
                frame_width - 1,
            )

            label_y1 = max(
                label_y1,
                0,
            )

            # -----------------------------------------------------
            # LABEL BACKGROUND
            # -----------------------------------------------------

            cv2.rectangle(
                frame,
                (label_x1, label_y1),
                (label_x2, label_y2),
                (0, 255, 0),
                -1,
            )

            # -----------------------------------------------------
            # LABEL TEXT
            # -----------------------------------------------------

            cv2.putText(
                frame,
                label,
                (
                    label_x1 + padding,
                    label_y2 - padding - baseline,
                ),
                font,
                font_scale,
                (0, 0, 0),
                text_thickness,
                cv2.LINE_AA,
            )

            # -----------------------------------------------------
            # DRAW SKELETON
            # -----------------------------------------------------

            for start, end in self.SKELETON:

                if (
                    start >= len(points)
                    or end >= len(points)
                ):
                    continue

                x_start, y_start = (
                    points[start].astype(int)
                )

                x_end, y_end = (
                    points[end].astype(int)
                )

                if (
                    0 <= x_start < frame_width
                    and 0 <= y_start < frame_height
                    and 0 <= x_end < frame_width
                    and 0 <= y_end < frame_height
                ):

                    cv2.line(
                        frame,
                        (x_start, y_start),
                        (x_end, y_end),
                        (255, 255, 0),
                        skeleton_thickness,
                        cv2.LINE_AA,
                    )

            # -----------------------------------------------------
            # DRAW KEYPOINTS
            # -----------------------------------------------------

            for point_index, point in enumerate(points):

                x, y = point.astype(int)

                if not (
                    0 <= x < frame_width
                    and 0 <= y < frame_height
                ):
                    continue

                if confidence is not None:

                    if (
                        point_index < len(confidence)
                        and confidence[point_index] < 0.25
                    ):
                        continue

                cv2.circle(
                    frame,
                    (x, y),
                    keypoint_radius,
                    (0, 0, 255),
                    -1,
                    cv2.LINE_AA,
                )

                cv2.circle(
                    frame,
                    (x, y),
                    max(
                        keypoint_radius // 2,
                        2,
                    ),
                    (255, 255, 255),
                    -1,
                    cv2.LINE_AA,
                )

        # ---------------------------------------------------------
        # CACHE FINAL ANNOTATED FRAME
        # ---------------------------------------------------------

        self.last_processed_frame = frame.copy()

        return self.last_processed_frame

    # =================================================
    # ANALYTICS METHODS
    # =================================================

    def get_activity_summary(self):
        """
        Return activity summary for all tracked people.
        """

        return self.activity_history.get_summary()

    def get_person_history(
        self,
        person_id: int,
    ):
        """
        Return activity history for one person.
        """

        return self.activity_history.get_person_history(
            person_id
        )

    def get_active_ids(self):
        """
        Return IDs currently present in history.
        """

        return self.activity_history.get_active_ids()
    
    def get_fall_alerts(self):
        """
        Return detected fall alerts.
        """
        return self.fall_alerts