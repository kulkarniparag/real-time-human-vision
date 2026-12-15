
import time


class FPSCounter:
    def __init__(self):
        self.previous_time = time.perf_counter()
        self.fps = 0.0

    def update(self):
        current_time = time.perf_counter()
        elapsed = current_time - self.previous_time

        if elapsed > 0:
            instant_fps = 1.0 / elapsed

            # Smooth FPS fluctuations
            self.fps = (
                0.9 * self.fps + 0.1 * instant_fps
                if self.fps > 0
                else instant_fps
            )

        self.previous_time = current_time
        return self.fps
