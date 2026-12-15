
import cv2
import time

from src.core.camera import Camera
from src.core.fps import FPSCounter
from src.core.config import WINDOW_NAME

from src.detectors.face_detector import FaceDetector
from src.analytics.face_analytics import FaceAnalytics


def main():

    camera = Camera()
    fps_counter = FPSCounter()

    face_detector = None
    face_analytics = FaceAnalytics()

    start_time = time.perf_counter()

    try:
        camera.start()
        face_detector = FaceDetector()

        while True:

            frame = camera.read()

            if frame is None:
                print("[WARNING] Camera frame unavailable.")
                break

            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            # Facial landmark detection
            frame, face_count, blendshapes = face_detector.process(
                frame, timestamp_ms
            )

            # Facial analytics
            metrics = face_analytics.process(blendshapes)

            fps = fps_counter.update()

            # Display analytics
            information = [
                f"FPS: {fps:.1f}",
                f"Faces: {face_count}",
                f"Blink Count: {metrics['blink_count']}",
                f"Eye State: {metrics['eye_state']}",
                f"Smile Score: {metrics['smile_score']:.2f}",
                f"Jaw Score: {metrics['jaw_score']:.2f}",
                f"Activity: {metrics['facial_activity']}"
            ]

            y_position = 35

            for text in information:

                cv2.putText(
                    frame,
                    text,
                    (20, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                y_position += 30

            cv2.putText(
                frame,
                "Press Q to exit",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")

    finally:

        if face_detector is not None:
            face_detector.close()

        camera.stop()


if __name__ == "__main__":
    main()
