import cv2
import time
from pathlib import Path

from app.vision.video_processor import VideoProcessor


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = "test_video.mp4"
MODEL_PATH = "yolo11n-pose.pt"

# Processing resolution.
# Lower = faster, higher = better detection detail.
PROCESS_MAX_HEIGHT = 960

# Display window
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

WINDOW_NAME = "Pose Activity Platform"


# ============================================================
# RESIZE WHILE PRESERVING ASPECT RATIO
# ============================================================

def resize_keep_aspect(frame, max_height=960):
    """
    Resize frame while preserving its original aspect ratio.

    No stretching.
    No cropping.
    """

    height, width = frame.shape[:2]

    if height <= max_height:
        return frame

    scale = max_height / height

    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


# ============================================================
# FIT COMPLETE VIDEO INSIDE DISPLAY
# ============================================================
import numpy as np
def fit_to_screen(frame, display_width, display_height):
    """
    Fit the complete video inside the display window.

    - Preserves original aspect ratio
    - Does NOT stretch
    - Does NOT crop
    - Shows the complete portrait video
    - Uses black bars when necessary
    """

    frame_height, frame_width = frame.shape[:2]

    # Calculate scale while preserving aspect ratio
    scale = min(
        display_width / frame_width,
        display_height / frame_height
    )

    new_width = int(frame_width * scale)
    new_height = int(frame_height * scale)

    # Resize without distortion
    resized = cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Create black display canvas
    canvas = np.zeros(
        (display_height, display_width, 3),
        dtype=np.uint8
    )

    # Center the video
    x_offset = (display_width - new_width) // 2
    y_offset = (display_height - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas

# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("==============================")
    print("POSE ACTIVITY PLATFORM")
    print("==============================")
    print("Press Q to quit.")
    print()

    # --------------------------------------------------------
    # Check video
    # --------------------------------------------------------

    video_path = Path(VIDEO_PATH)

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {VIDEO_PATH}"
        )

    original_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    original_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print(
        f"Source dimensions: "
        f"{original_width} x {original_height}"
    )

    print(f"FPS: {fps:.2f}")

    print(
        f"Display canvas: "
        f"{DISPLAY_WIDTH} x {DISPLAY_HEIGHT}"
    )

    # --------------------------------------------------------
    # Create processor
    # --------------------------------------------------------

    processor = VideoProcessor(
        model_path=MODEL_PATH
    )

    # --------------------------------------------------------
    # Create resizable window
    # --------------------------------------------------------

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW_NAME,
        DISPLAY_WIDTH,
        DISPLAY_HEIGHT
    )

    # --------------------------------------------------------
    # Processing variables
    # --------------------------------------------------------

    frame_count = 0

    start_time = time.time()

    print()
    print("Video processing started...")
    print()

    # ========================================================
    # VIDEO LOOP
    # ========================================================

    while True:

        success, frame = cap.read()

        if not success:
            print("Video finished.")
            break

        frame_count += 1

        # ----------------------------------------------------
        # Resize ONLY for AI processing
        #
        # This is the important speed improvement.
        #
        # Original:
        # 2160 x 3840
        #
        # Processing:
        # approximately 540 x 960
        #
        # Aspect ratio remains exactly the same.
        # ----------------------------------------------------

        processing_frame = resize_keep_aspect(
            frame,
            max_height=PROCESS_MAX_HEIGHT
        )

        # ----------------------------------------------------
        # YOLO + Tracking + Activity Recognition
        # ----------------------------------------------------

        processed_frame = processor.process_frame(
            processing_frame
        )

        # ----------------------------------------------------
        # Fit COMPLETE processed video into screen
        #
        # No stretching
        # No cropping
        # No distortion
        # ----------------------------------------------------

        display_frame = fit_to_screen(
            processed_frame,
            DISPLAY_WIDTH,
            DISPLAY_HEIGHT
        )

        # ----------------------------------------------------
        # Show frame
        # ----------------------------------------------------

        cv2.imshow(
            WINDOW_NAME,
            display_frame
        )

        # ----------------------------------------------------
        # Keyboard
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("Video stopped by user.")
            break

        # ESC also exits
        if key == 27:
            print("Video stopped by user.")
            break

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if frame_count % 25 == 0:

            elapsed = time.time() - start_time

            processing_fps = (
                frame_count / elapsed
                if elapsed > 0
                else 0
            )

            if total_frames > 0:

                progress = (
                    frame_count /
                    total_frames
                ) * 100

                print(
                    f"\rProgress: "
                    f"{progress:5.1f}% | "
                    f"Frames: {frame_count}/"
                    f"{total_frames} | "
                    f"Processing FPS: "
                    f"{processing_fps:.2f}",
                    end=""
                )

            else:

                print(
                    f"\rFrames: {frame_count} | "
                    f"Processing FPS: "
                    f"{processing_fps:.2f}",
                    end=""
                )

    # ========================================================
    # CLEANUP
    # ========================================================

    cap.release()

    cv2.destroyAllWindows()

    elapsed = time.time() - start_time

    print()
    print()
    print("==============================")
    print("PROCESSING COMPLETE")
    print("==============================")
    print(f"Frames processed: {frame_count}")
    print(f"Time taken: {elapsed:.2f} seconds")

    if elapsed > 0:
        print(
            f"Average processing FPS: "
            f"{frame_count / elapsed:.2f}"
        )

    print()
    print("Video window closed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()