
import cv2
import time

from src.core.camera import Camera
from src.core.fps import FPSCounter
from src.core.config import WINDOW_NAME
from src.detectors.pose_detector import PoseDetector


def main():

    camera = Camera()
    fps_counter = FPSCounter()

    pose_detector = None
    start_time = time.perf_counter()

    try:

        camera.start()
        pose_detector = PoseDetector()

        while True:

            frame = camera.read()

            if frame is None:
                print("[WARNING] Camera frame unavailable.")
                break

            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            frame, pose_count = pose_detector.process(
                frame,
                timestamp_ms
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
                f"People detected: {pose_count}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Pose Estimation | Press Q to exit",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow("Human Pose Estimation", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")

    finally:

        if pose_detector is not None:
            pose_detector.close()

        camera.stop()


if __name__ == "__main__":
    main()
