
from pathlib import Path
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import (
    drawing_utils,
    drawing_styles
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "pose"
    / "pose_landmarker_lite.task"
)


class PoseDetector:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Pose model not found: {MODEL_PATH}"
            )

        base_options = python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        )

        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            output_segmentation_masks=False
        )

        self.detector = vision.PoseLandmarker.create_from_options(
            options
        )

        print("[INFO] Pose Landmarker initialized.")

    def process(self, frame, timestamp_ms):

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        pose_count = len(result.pose_landmarks)

        if result.pose_landmarks:

            for pose_landmarks in result.pose_landmarks:

                drawing_utils.draw_landmarks(
                    image=rgb_frame,
                    landmark_list=pose_landmarks,
                    connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
                    landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style()
                )

        processed_frame = cv2.cvtColor(
            rgb_frame,
            cv2.COLOR_RGB2BGR
        )

        return processed_frame, pose_count

    def close(self):

        self.detector.close()

        print("[INFO] Pose Landmarker closed.")
