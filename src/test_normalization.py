
import numpy as np
from src.sign_language.landmark_extractor import normalize_hands

# Simulate one hand with 21 landmarks.
sample_hand = {
    "handedness": "Right",
    "landmarks": [[0.5, 0.5, 0.0] for _ in range(21)]
}

features = normalize_hands([sample_hand])

print("Feature shape:", features.shape)
print("Feature count:", len(features))
print("All values finite:", np.isfinite(features).all())
print("Left hand present:", features[126])
print("Right hand present:", features[127])

assert features.shape == (128,)
assert np.isfinite(features).all()
assert features[126] == 0.0
assert features[127] == 1.0

print("Normalization test passed!")
