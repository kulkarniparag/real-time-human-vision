# 🤟 Real-Time Indian Sign Language (ISL) Interpreter

**A Computer Vision and Machine Learning Project for Real-Time Indian Sign Language Alphabet Recognition**

<p align="center">
  <b>MediaPipe · OpenCV · Python · Scikit-learn · Random Forest</b>
</p>

---

## 📌 Overview

The **Real-Time Indian Sign Language (ISL) Interpreter** is a computer vision and machine learning project designed to recognize Indian Sign Language hand gestures through a live webcam feed.

The project uses MediaPipe Hand Landmarker to extract 3D hand landmarks, a custom landmark normalization pipeline to generate numerical features, and a Random Forest classifier to predict alphabet signs.

The recognized letters are displayed in real time and can be combined into sequential text using an interactive sentence builder.

The project is being developed as a lightweight, locally running computer vision application, optimized for practical execution on Apple Silicon devices.

## 🎯 Project Objectives

- Detect and track up to two hands in real time.
- Extract 21 landmarks from each detected hand.
- Normalize hand landmarks into a consistent feature representation.
- Recognize ISL alphabet hand configurations (A–Z).
- Generate text from sequentially recognized letters.
- Reduce duplicate predictions using stability and release detection.
- Establish a foundation for recognizing common ISL words and phrases.

## ✨ Key Features

| Feature | Description |
|---|---|
| Real-time hand detection | Detects up to two hands using MediaPipe |
| 3D landmark extraction | Extracts 21 landmarks per hand |
| Landmark normalization | Generates a fixed 128-feature vector |
| Alphabet classification | Random Forest-based A–Z prediction |
| Live prediction | Displays recognized letters and confidence |
| Sequential text generation | Combines recognized letters into text |
| Duplicate suppression | Requires hand release before accepting another letter |
| Interactive controls | Supports spacing, deletion and clearing text |
| Lightweight execution | Runs locally without a cloud inference service |

## 🏗️ System Architecture

The project follows a modular computer vision pipeline.

```mermaid
flowchart TD
    A[Webcam Input] --> B[OpenCV Camera Module]
    B --> C[MediaPipe Hand Landmarker]
    C --> D[Hand Landmark Extraction]
    D --> E[128 Feature Normalization]
    E --> F[Trained Random Forest Model]
    F --> G[Alphabet Prediction]
    G --> H[Confidence and Stability Check]
    H --> I[Duplicate Suppression]
    I --> J[Sentence Builder]
    J --> K[Live Text Output]
```

## 🧠 Machine Learning Pipeline

### 1. Hand Detection

MediaPipe Hand Landmarker is used to detect and track hands from webcam frames.

For every detected hand, the system extracts:

- 21 hand landmarks.
- Normalized X, Y and Z coordinates.
- Handedness information (left or right).

### 2. Landmark Normalization

Raw landmark coordinates can vary depending on hand position and camera distance.

The normalization pipeline:

- Uses the detected wrist positions to calculate a common origin.
- Estimates hand scale using the wrist and middle-finger MCP landmark.
- Normalizes coordinates using the estimated scale.
- Preserves the relative arrangement of both hands.
- Adds two hand-presence indicators.

**Feature representation:**

| Component | Features |
|---|---:|
| Left hand | 21 × 3 = 63 |
| Right hand | 21 × 3 = 63 |
| Hand-presence indicators | 2 |
| **Total** | **128** |

### 3. Dataset Collection

A custom webcam-based data collection tool was developed to capture labeled hand landmarks.

The initial alphabet dataset contains:

- 26 alphabet classes.
- 1,368 total samples.
- Approximately 52–53 samples per letter.
- 128 numerical features per sample.
- CSV-based dataset storage.

Dataset location:

```text
datasets/
└── alphabet/
    └── raw/
        └── isl_alphabet_landmarks.csv
```

### 4. Model Training

A Random Forest classifier from Scikit-learn is used for alphabet classification.

**Training configuration:**

| Parameter | Value |
|---|---|
| Algorithm | Random Forest |
| Number of estimators | 150 |
| Maximum depth | 20 |
| Class weighting | Balanced |
| Random state | 42 |
| Train/test split | 80/20 |
| Evaluation | Stratified split |

The trained model is saved using Joblib.

```text
models/
└── sign_language/
    └── alphabet/
        └── isl_alphabet_rf.joblib
```

## 📊 Initial Model Results

The first training run produced the following results:

| Evaluation Metric | Result |
|---|---:|
| Test accuracy | 100.00% |
| Test samples | 274 |
| Alphabet classes | 26 |
| Macro precision | 1.00 |
| Macro recall | 1.00 |
| Macro F1-score | 1.00 |

Every alphabet class achieved a reported precision, recall and F1-score of 1.00 on this test split.

**Important evaluation note:** These results come from a random stratified split of samples collected through the same collection process. Similar samples from the same signer or recording session may appear in both training and testing sets. Therefore, the result is an initial benchmark, not proof of 100% real-world accuracy or generalization to unseen signers.

Independent testing across different signers, sessions, backgrounds and lighting conditions is still required.

## 💻 Real-Time Recognition

The live recognition module connects the trained classifier to the webcam.

Its processing sequence:

1. Capture webcam frames.
2. Detect hand landmarks.
3. Normalize landmarks into 128 features.
4. Generate alphabet predictions.
5. Calculate prediction confidence.
6. Require a stable prediction.
7. Accept the letter into the sentence.
8. Wait for hand release before accepting another letter.

The application also supports:

| Key | Action |
|---|---|
| SPACE | Insert a space |
| BACKSPACE | Delete the last character |
| C | Clear the sentence |
| Q | Exit the application |

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Webcam access and image processing |
| MediaPipe | Hand detection and landmark extraction |
| NumPy | Numerical feature processing |
| Scikit-learn | Machine learning and classification |
| Joblib | Model serialization |
| CSV | Dataset storage |
| VS Code | Development environment |
| Git & GitHub | Version control |

## 📁 Project Structure

```text
real-time-human-vision/
│
├── src/
│   ├── core/
│   │   ├── camera.py
│   │   ├── config.py
│   │   └── fps.py
│   │
│   ├── detectors/
│   │   ├── face_detector.py
│   │   ├── pose_detector.py
│   │   └── hand_detector.py
│   │
│   ├── sign_language/
│   │   ├── sign_config.py
│   │   ├── landmark_extractor.py
│   │   ├── train_alphabet.py
│   │   ├── live_alphabet.py
│   │   └── collect_alphabet_data.py
│   │
│   ├── interpreter/
│   │   ├── sentence_builder.py
│   │   └── word_scheduler.py
│   │
│   ├── analytics/
│   │   └── face_analytics.py
│   │
│   └── sign_demo.py
│
├── datasets/
│   └── alphabet/
│       ├── raw/
│       └── processed/
│
├── models/
│   ├── face/
│   ├── pose/
│   ├── hands/
│   └── sign_language/
│       └── alphabet/
│
├── scripts/
├── tests/
├── outputs/
├── docs/
│
├── requirements.txt
├── .gitignore
└── README.md
```

*The structure above represents the main project modules; some directories are reserved for future development.*

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.11+ (use a version compatible with the installed MediaPipe release).
- Webcam.
- VS Code or another Python IDE.
- Git.

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd real-time-human-vision
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install scikit-learn joblib
```

### 4. Download the MediaPipe Hand Landmarker model

Create the model directory:

```bash
mkdir -p models/hands
```

Download the model:

```bash
curl -L "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o models/hands/hand_landmarker.task
```

### 5. Run the hand tracking demo

```bash
python -m src.sign_demo
```

### 6. Collect alphabet data

```bash
python -m src.sign_language.collect_alphabet_data
```

Use A–Z to select a label, SPACE to capture a sample and Q to exit.

### 7. Train the classifier

```bash
python -m src.sign_language.train_alphabet
```

### 8. Start real-time alphabet recognition

```bash
python -m src.sign_language.live_alphabet
```

## 🚀 Current Development Status

| Module | Status |
|---|---|
| Camera integration | Completed |
| Face landmark detection | Completed |
| Face analytics prototype | Completed |
| Pose landmark detection | Completed |
| Hand landmark detection | Completed |
| Two-hand tracking | Completed |
| Landmark normalization | Completed |
| Alphabet dataset collection | Completed |
| Dataset validation | Completed |
| Random Forest training | Completed |
| Initial model evaluation | Completed |
| Live alphabet recognition | Implemented |
| Independent signer evaluation | Pending |
| Movement-based alphabet recognition | Pending |
| Common ISL word recognition | Planned |
| Sentence-level sign translation | Planned |

## 🔬 Limitations and Future Improvements

This project is currently an **ISL alphabet recognition prototype**, not a complete Indian Sign Language translator.

Natural sign language communication involves much more than static hand configurations. It can include:

- Hand movement and temporal information.
- Two-hand coordination.
- Facial expressions.
- Body posture and movement.
- Spatial relationships.
- ISL grammar and sentence structure.

The current alphabet model primarily learns static landmark patterns. Movement-dependent letters and signs require temporal data collection and a separate sequence-recognition approach.

### Future Roadmap

**Phase 1 — Robust Alphabet Recognition**
- Collect more diverse training examples.
- Test across multiple signers.
- Evaluate different lighting and backgrounds.
- Improve confidence calibration.
- Add temporal recognition for movement-based letters.

**Phase 2 — Common ISL Vocabulary**
- Build a verified dataset of common ISL words and phrases.
- Collect landmark sequences rather than isolated frames.
- Train lightweight temporal classifiers.
- Explore DTW, sequence models and MediaPipe Pose/Face features where appropriate.

**Phase 3 — Interpreter Development**
- Combine alphabet and word recognition.
- Improve sequential text generation.
- Introduce context-aware text processing.
- Develop a more complete interpreter interface.
- Evaluate recognition with fluent ISL signers.

## 🌟 Why This Project?

The project explores how computer vision and machine learning can contribute to accessibility and communication technology.

It demonstrates a practical end-to-end machine learning workflow:

- Real-time computer vision.
- Landmark-based feature engineering.
- Custom dataset collection.
- Supervised machine learning.
- Model evaluation.
- Live inference.
- Modular software architecture.

The focus is on building a lightweight, understandable and extensible system rather than relying entirely on large pre-trained image classification models.

## 🤝 Contributions

Contributions, suggestions and improvements are welcome.

Potential areas for collaboration include:
- ISL dataset collection.
- Sign language validation.
- Model evaluation.
- Temporal gesture recognition.
- Interface development.

## ⚠️ Dataset and Accessibility Disclaimer

This project is experimental and should not be used as a substitute for qualified human interpreters.

ISL labels and sign definitions should be validated using reliable Indian Sign Language references and, ideally, fluent or native ISL signers.

Dataset sources, licensing and permissions should be documented before redistributing collected or third-party data.

## 👨‍💻 Author

**Parag Kulkarni**

B.Tech — Artificial Intelligence & Machine Learning

GitHub: https://github.com/kulkarniparag

LinkedIn: https://www.linkedin.com/in/parag-kulkarni-/

---

<p align="center">
  <b>Building practical AI solutions for a more accessible future. 🤟</b>
</p>
