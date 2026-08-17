from pathlib import Path
from typing import Optional

import numpy as np
from ultralytics import YOLO


class PoseEstimator:
    """
    Wrapper around the Ultralytics YOLO Pose model.

    Responsible only for:
    - loading the model
    - running pose estimation
    - returning YOLO results

    Tracking and activity recognition are handled elsewhere.
    """

    def __init__(
        self,
        model_path: str = "yolo11n-pose.pt",
        confidence: float = 0.5,
        imgsz: int = 480,
    ):
        self.model_path = Path(model_path)
        self.confidence = confidence
        
        self.imgsz = imgsz

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Pose model not found: {self.model_path}"
            )

        self.model = YOLO(str(self.model_path))

    def predict(self, source):
        """
        Run pose estimation on an image, frame, or video source.
        """

        return self.model(
            source,
            conf=self.confidence,
            imgsz=self.imgsz,
            verbose=False,
        )

    def track(self, source, persist: bool = True):
        """
        Run pose estimation with object tracking.

        persist=True keeps tracking IDs consistent
        across sequential frames.
        """

        return self.model.track(
            source,
            conf=self.confidence,
            imgsz=self.imgsz,
            persist=persist,
            tracker="bytetrack.yaml",
            verbose=False,
        )

    def normalize_pose(
        self,
        keypoints,
        confidence: Optional[object] = None,
    ):
        """
        Normalize keypoint coordinates relative to
        their bounding box center and scale.
        """

        points = np.array(
            keypoints,
            dtype=np.float32,
        )

        if points.size == 0:
            return points

        min_xy = np.min(points, axis=0)
        max_xy = np.max(points, axis=0)

        center = (
            min_xy + max_xy
        ) / 2.0

        scale = np.linalg.norm(
            max_xy - min_xy
        )

        if scale == 0:
            scale = 1.0

        normalized = (
            points - center
        ) / scale

        return normalized