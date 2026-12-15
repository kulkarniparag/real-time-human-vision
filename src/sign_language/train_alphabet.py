
import csv
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    PROJECT_ROOT
    / "datasets"
    / "alphabet"
    / "raw"
    / "isl_alphabet_landmarks.csv"
)

MODEL_DIR = PROJECT_ROOT / "models" / "sign_language" / "alphabet"
MODEL_PATH = MODEL_DIR / "isl_alphabet_rf.joblib"


def main():
    print("\n[INFO] Loading dataset...")

    with open(DATASET, newline="") as file:
        rows = list(csv.DictReader(file))

    X = np.array([
        [float(row[f"feature_{i}"]) for i in range(128)]
        for row in rows
    ], dtype=np.float32)

    y = np.array([row["label"] for row in rows])

    print("[INFO] Dataset shape:", X.shape)
    print("[INFO] Classes:", len(np.unique(y)))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("[INFO] Training samples:", len(X_train))
    print("[INFO] Testing samples:", len(X_test))

    print("\n[INFO] Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n========== TRAINING RESULTS ==========")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=sorted(np.unique(y))
    ))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("\n[SUCCESS] Model saved!")
    print("Location:", MODEL_PATH)
    print("======================================")


if __name__ == "__main__":
    main()
