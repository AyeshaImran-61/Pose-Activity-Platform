import numpy as np


LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6

LEFT_HIP = 11
RIGHT_HIP = 12

LEFT_ANKLE = 15
RIGHT_ANKLE = 16


def _center(
    pose: np.ndarray,
    first_index: int,
    second_index: int,
) -> np.ndarray | None:
    """Calculate the center between two keypoints."""

    points = np.array(
        [
            pose[first_index],
            pose[second_index],
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(points)):
        return None

    return np.mean(points, axis=0)


def detect_fall(sequence: np.ndarray) -> float:
    """
    Detect a possible fall using temporal pose information.

    The detector looks for:
        1. A relatively upright starting posture.
        2. Downward body movement.
        3. A low/horizontal final posture.

    Returns:
        Confidence between 0.0 and 1.0.
    """

    if sequence.ndim != 3:
        return 0.0

    if sequence.shape[1:] != (17, 2):
        return 0.0

    if len(sequence) < 10:
        return 0.0

    # --------------------------------------------------
    # Calculate torso centers throughout the sequence
    # --------------------------------------------------

    torso_centers = []

    for pose in sequence:

        shoulder_center = _center(
            pose,
            LEFT_SHOULDER,
            RIGHT_SHOULDER,
        )

        hip_center = _center(
            pose,
            LEFT_HIP,
            RIGHT_HIP,
        )

        if (
            shoulder_center is None
            or hip_center is None
        ):
            continue

        center = (
            shoulder_center + hip_center
        ) / 2.0

        torso_centers.append(center)

    if len(torso_centers) < 10:
        return 0.0

    torso_centers = np.asarray(
        torso_centers,
        dtype=float,
    )

    # --------------------------------------------------
    # Compare beginning and ending body position
    # --------------------------------------------------

    start_window = torso_centers[
        : max(3, len(torso_centers) // 5)
    ]

    end_window = torso_centers[
        -max(3, len(torso_centers) // 5):
    ]

    start_center = np.mean(
        start_window,
        axis=0,
    )

    end_center = np.mean(
        end_window,
        axis=0,
    )

    # Positive Y means movement downward in image coordinates.
    downward_displacement = (
        end_center[1] - start_center[1]
    )

    # --------------------------------------------------
    # Calculate body width / height
    # --------------------------------------------------

    final_pose = sequence[-1]

    shoulder_center = _center(
        final_pose,
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
    )

    hip_center = _center(
        final_pose,
        LEFT_HIP,
        RIGHT_HIP,
    )

    if (
        shoulder_center is None
        or hip_center is None
    ):
        return 0.0

    torso_vector = (
        shoulder_center - hip_center
    )

    torso_height = abs(torso_vector[1])
    torso_width = abs(torso_vector[0])

    # --------------------------------------------------
    # Detect horizontal/low final posture
    # --------------------------------------------------

    horizontal_posture = (
        torso_width > torso_height
    )

    # --------------------------------------------------
    # Score the fall
    # --------------------------------------------------

    if (
        downward_displacement >= 0.25
        and horizontal_posture
    ):
        return 1.0

    if (
        downward_displacement >= 0.15
        and horizontal_posture
    ):
        return 0.8

    if downward_displacement >= 0.10:
        return 0.5

    return 0.0