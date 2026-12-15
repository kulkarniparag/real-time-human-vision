
import time


class WordScheduler:

    def __init__(
        self,
        stable_seconds=0.8,
        next_sign_delay=1.2,
        display_seconds=2.0
    ):

        self.stable_seconds = stable_seconds
        self.next_sign_delay = next_sign_delay
        self.display_seconds = display_seconds

        self.candidate = None
        self.candidate_since = None
        self.last_accepted = 0

        self.display_text = ""
        self.display_until = 0

    def process(self, prediction, confidence, threshold=0.75):

        now = time.monotonic()

        if confidence < threshold or not prediction:
            self.candidate = None
            self.candidate_since = None
            return None

        if prediction != self.candidate:
            self.candidate = prediction
            self.candidate_since = now
            return None

        stable = (
            now - self.candidate_since >= self.stable_seconds
        )

        ready = (
            now - self.last_accepted >= self.next_sign_delay
        )

        if stable and ready:

            self.last_accepted = now

            self.display_text = prediction
            self.display_until = now + self.display_seconds

            # Require a new stable observation before another acceptance.
            self.candidate = None
            self.candidate_since = None

            return prediction

        return None

    def get_display_text(self):

        if time.monotonic() <= self.display_until:
            return self.display_text

        return ""
