
class FaceAnalytics:

    def __init__(self):
        self.blink_count = 0
        self.eyes_closed = False

        self.blink_close_threshold = 0.60
        self.blink_open_threshold = 0.35

    def process(self, blendshapes):

        if not blendshapes:
            return {
                "blink_count": self.blink_count,
                "eye_state": "No face",
                "smile_score": 0.0,
                "jaw_score": 0.0,
                "facial_activity": "No face detected"
            }

        # Extract eye blink scores
        left_blink = blendshapes.get("eyeBlinkLeft", 0.0)
        right_blink = blendshapes.get("eyeBlinkRight", 0.0)

        average_blink = (left_blink + right_blink) / 2

        # Hysteresis prevents rapid state switching.
        if average_blink >= self.blink_close_threshold:
            self.eyes_closed = True

        elif average_blink <= self.blink_open_threshold:
            if self.eyes_closed:
                self.blink_count += 1

            self.eyes_closed = False

        eye_state = "Closed" if self.eyes_closed else "Open"

        # Smile intensity from both sides of the mouth
        left_smile = blendshapes.get("mouthSmileLeft", 0.0)
        right_smile = blendshapes.get("mouthSmileRight", 0.0)

        smile_score = (left_smile + right_smile) / 2

        # Jaw opening intensity
        jaw_score = blendshapes.get("jawOpen", 0.0)

        # Describe facial movement, not emotional state.
        if smile_score >= 0.50:
            facial_activity = "Smile movement"

        elif jaw_score >= 0.50:
            facial_activity = "Jaw opening"

        elif blendshapes.get("browInnerUp", 0.0) >= 0.50:
            facial_activity = "Eyebrow movement"

        else:
            facial_activity = "Low facial activity"

        return {
            "blink_count": self.blink_count,
            "eye_state": eye_state,
            "smile_score": smile_score,
            "jaw_score": jaw_score,
            "facial_activity": facial_activity
        }
