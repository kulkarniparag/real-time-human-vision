
from pathlib import Path
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "face" / "face_landmarker.task"


class FaceDetector:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Face model not found: {MODEL_PATH}"
            )

        base_options = python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False
        )

        self.detector = vision.FaceLandmarker.create_from_options(
            options
        )

        print("[INFO] Face Landmarker initialized.")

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

        # Initialize before checking for a detected face.
        blendshapes = {}

        if result.face_landmarks:

            for landmarks in result.face_landmarks:

                # Complete face mesh
                drawing_utils.draw_landmarks(
                    image=rgb_frame,
                    landmark_list=landmarks,
                    connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style()
                )

                # Facial contours
                drawing_utils.draw_landmarks(
                    image=rgb_frame,
                    landmark_list=landmarks,
                    connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=drawing_styles.get_default_face_mesh_contours_style()
                )

                # Left iris
                drawing_utils.draw_landmarks(
                    image=rgb_frame,
                    landmark_list=landmarks,
                    connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style()
                )

                # Right iris
                drawing_utils.draw_landmarks(
                    image=rgb_frame,
                    landmark_list=landmarks,
                    connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style()
                )

            # Extract blendshape scores
            if result.face_blendshapes:

                for category in result.face_blendshapes[0]:

                    blendshapes[category.category_name] = (
                        category.score
                    )

        processed_frame = cv2.cvtColor(
            rgb_frame,
            cv2.COLOR_RGB2BGR
        )

        return (
            processed_frame,
            len(result.face_landmarks),
            blendshapes
        )

    def close(self):

        self.detector.close()

        print("[INFO] Face Landmarker closed.")
