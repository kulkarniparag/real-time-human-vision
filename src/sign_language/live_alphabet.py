
import time
from pathlib import Path

import cv2
import joblib
import numpy as np

from src.core.camera import Camera
from src.detectors.hand_detector import HandDetector
from src.sign_language.landmark_extractor import (
    normalize_hands,
    draw_hand_landmarks
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "sign_language"
    / "alphabet"
    / "isl_alphabet_rf.joblib"
)

CONFIDENCE_THRESHOLD = 0.75
STABLE_SECONDS = 0.7
RELEASE_SECONDS = 0.5


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("[INFO] Loading ISL alphabet model...")
    model = joblib.load(MODEL_PATH)

    camera = Camera()
    detector = HandDetector()

    sentence = ""

    candidate = None
    candidate_since = None
    locked = False
    no_hand_since = None

    try:
        camera.start()

        print("\n========== LIVE ISL RECOGNITION ==========")
        print("Hold a handshape steadily to recognize it.")
        print("Release your hand before showing the next letter.")
        print("SPACE = Space | BACKSPACE = Delete")
        print("C = Clear sentence | Q = Quit")
        print("==========================================\n")

        while True:
            frame = camera.read()

            if frame is None:
                continue

            timestamp_ms = int(time.monotonic() * 1000)

            frame, hand_data = detector.process(
                frame,
                timestamp_ms
            )

            draw_hand_landmarks(frame, hand_data)

            prediction = None
            confidence = 0.0

            if hand_data:
                no_hand_since = None

                features = normalize_hands(hand_data).reshape(1, -1)

                probabilities = model.predict_proba(features)[0]
                best_index = int(np.argmax(probabilities))

                prediction = str(model.classes_[best_index])
                confidence = float(probabilities[best_index])

                if confidence >= CONFIDENCE_THRESHOLD and not locked:
                    if prediction != candidate:
                        candidate = prediction
                        candidate_since = time.monotonic()

                    elif (
                        time.monotonic() - candidate_since
                        >= STABLE_SECONDS
                    ):
                        sentence += prediction
                        print("[RECOGNIZED]", prediction, "->", sentence)

                        locked = True
                        candidate = None
                        candidate_since = None
                else:
                    candidate = None
                    candidate_since = None

            else:
                candidate = None
                candidate_since = None

                if locked:
                    if no_hand_since is None:
                        no_hand_since = time.monotonic()

                    elif (
                        time.monotonic() - no_hand_since
                        >= RELEASE_SECONDS
                    ):
                        locked = False
                        no_hand_since = None

            # Prediction display
            display_prediction = prediction or "--"

            cv2.putText(
                frame,
                f"Prediction: {display_prediction}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.1f}%",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Sentence: {sentence[-35:]}",
                (15, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            status = "Release hand for next letter" if locked else "Ready"

            cv2.putText(
                frame,
                status,
                (15, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            cv2.imshow("ISL Real-Time Alphabet Recognition", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord(" "):
                if sentence and not sentence.endswith(" "):
                    sentence += " "

            elif key == 8:
                sentence = sentence[:-1]

            elif key == ord("c"):
                sentence = ""
                print("[INFO] Sentence cleared.")

    finally:
        camera.stop()
        detector.close()
        print("[INFO] Final text:", sentence)


if __name__ == "__main__":
    main()
