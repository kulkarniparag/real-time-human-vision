
import cv2

from src.core.config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT
)


class Camera:
    def __init__(self, camera_index=CAMERA_INDEX):
        self.camera_index = camera_index
        self.capture = None

    def start(self):
        self.capture = cv2.VideoCapture(self.camera_index)

        if not self.capture.isOpened():
            raise RuntimeError(
                "Unable to access webcam. Check camera permissions."
            )

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        print("[INFO] Camera started successfully.")

    def read(self):
        if self.capture is None or not self.capture.isOpened():
            raise RuntimeError("Camera is not initialized.")

        success, frame = self.capture.read()

        if not success:
            return None

        return cv2.flip(frame, 1)

    def stop(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

        cv2.destroyAllWindows()
        print("[INFO] Camera stopped.")
