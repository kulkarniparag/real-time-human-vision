
from pathlib import Path
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "hands"
    / "hand_landmarker.task"
)


class HandDetector:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Hand Landmarker model not found: {MODEL_PATH}"
            )

        base_options = python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        )

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = vision.HandLandmarker.create_from_options(
            options
        )

        print("[INFO] ISL Hand Landmarker initialized.")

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

        hand_data = []

        height, width = frame.shape[:2]

        for index, landmarks in enumerate(result.hand_landmarks):

            handedness = "Unknown"

            if index < len(result.handedness):
                if result.handedness[index]:
                    handedness = (
                        result.handedness[index][0].category_name
                    )

            # Preserve normalized 3D coordinates.
            normalized_landmarks = [
                [landmark.x, landmark.y, landmark.z]
                for landmark in landmarks
            ]

            # Convert coordinates to image pixels.
            pixel_landmarks = [
                (
                    int(landmark.x * width),
                    int(landmark.y * height)
                )
                for landmark in landmarks
            ]

            hand_data.append({
                "handedness": handedness,
                "landmarks": normalized_landmarks,
                "pixel_landmarks": pixel_landmarks
            })

        return frame, hand_data

    def close(self):

        self.detector.close()

        print("[INFO] ISL Hand Landmarker closed.")
