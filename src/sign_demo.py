
import cv2
import time

from src.core.camera import Camera
from src.core.fps import FPSCounter

from src.detectors.hand_detector import HandDetector

from src.sign_language.landmark_extractor import (
    draw_hand_landmarks
)


def main():

    camera = Camera()
    fps_counter = FPSCounter()

    hand_detector = None

    start_time = time.perf_counter()

    try:

        camera.start()
        hand_detector = HandDetector()

        while True:

            frame = camera.read()

            if frame is None:
                break

            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            frame, hands = hand_detector.process(
                frame,
                timestamp_ms
            )

            frame = draw_hand_landmarks(
                frame,
                hands
            )

            fps = fps_counter.update()

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Hands detected: {len(hands)}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "ISL Landmark Capture | Press Q to exit",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "ISL Hand Landmark Capture",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")

    finally:

        if hand_detector is not None:
            hand_detector.close()

        camera.stop()


if __name__ == "__main__":
    main()
