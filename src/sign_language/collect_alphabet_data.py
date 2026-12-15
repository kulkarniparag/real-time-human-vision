
import csv
import time
from pathlib import Path

import cv2

from src.core.camera import Camera
from src.detectors.hand_detector import HandDetector
from src.sign_language.landmark_extractor import (
    normalize_hands,
    draw_hand_landmarks
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "datasets" / "alphabet" / "raw"
OUTPUT_FILE = OUTPUT_DIR / "isl_alphabet_landmarks.csv"

FEATURE_COUNT = 128


def initialize_csv():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not OUTPUT_FILE.exists():
        header = ["label", "timestamp"]

        header.extend(
            [f"feature_{i}" for i in range(FEATURE_COUNT)]
        )

        with open(OUTPUT_FILE, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)


def main():
    initialize_csv()

    camera = Camera()
    detector = HandDetector()

    selected_label = None
    sample_count = 0

    try:
        camera.start()

        print("\n========== ISL DATA COLLECTOR ==========")
        print("Press A-Z to select an alphabet label.")
        print("Press SPACE to capture a sample.")
        print("Press Q to quit.")
        print("========================================\n")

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

            # Display current label and hand count.
            cv2.putText(
                frame,
                f"Selected label: {selected_label or 'NONE'}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Hands detected: {len(hand_data)}",
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Samples this session: {sample_count}",
                (15, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "A-Z: Select | SPACE: Capture | Q: Quit",
                (15, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow("ISL Alphabet Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF

            # Quit collector.
            if key == ord("q"):
                break

            # Select alphabet label.
            if ord("a") <= key <= ord("z"):
                selected_label = chr(key).upper()
                print(f"[INFO] Selected label: {selected_label}")

            # Capture one sample.
            elif key == ord(" "):

                if selected_label is None:
                    print("[WARNING] Select a letter first.")
                    continue

                if not hand_data:
                    print("[WARNING] No hand detected.")
                    continue

                features = normalize_hands(hand_data)

                if features.shape != (FEATURE_COUNT,):
                    print("[ERROR] Invalid feature vector.")
                    continue

                row = [
                    selected_label,
                    time.time()
                ]

                row.extend(features.tolist())

                with open(
                    OUTPUT_FILE,
                    "a",
                    newline=""
                ) as file:

                    writer = csv.writer(file)
                    writer.writerow(row)

                sample_count += 1

                print(
                    f"[SAVED] Label: {selected_label} | "
                    f"Total samples: {sample_count}"
                )

    finally:
        camera.stop()
        detector.close()

        print("\n[INFO] Data collection stopped.")
        print(f"[INFO] Dataset location: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
