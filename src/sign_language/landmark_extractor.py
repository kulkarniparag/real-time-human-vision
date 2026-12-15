import numpy as np
import cv2

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def draw_hand_landmarks(frame, hand_data):

    for hand in hand_data:

        points = hand["pixel_landmarks"]

        # Draw connections
        for start, end in HAND_CONNECTIONS:

            cv2.line(
                frame,
                points[start],
                points[end],
                (0, 255, 0),
                2
            )

        # Draw joints
        for point in points:

            cv2.circle(
                frame,
                point,
                4,
                (0, 0, 255),
                -1
            )

        # Display handedness
        wrist_x, wrist_y = points[0]

        cv2.putText(
            frame,
            hand["handedness"],
            (wrist_x, max(20, wrist_y - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

    return frame


def normalize_hands(hand_data):
    """
    Convert up to two detected hands into a fixed 128-feature vector.

    Preserves the relative arrangement of both hands.
    Hand slots are ordered Left, then Right.
    """

    hand_slots = {
        "Left": None,
        "Right": None
    }

    for hand in hand_data:
        label = hand["handedness"]

        if label in hand_slots and hand_slots[label] is None:
            hand_slots[label] = np.asarray(
                hand["landmarks"], dtype=np.float32
            )

    present_hands = [
        points for points in hand_slots.values()
        if points is not None
    ]

    if not present_hands:
        return np.zeros(128, dtype=np.float32)

    # Use the midpoint between wrists as the common origin.
    wrists = np.array(
        [points[0] for points in present_hands],
        dtype=np.float32
    )
    center = wrists.mean(axis=0)

    # Estimate scale using the wrist-to-middle-finger MCP distance.
    palm_sizes = [
        np.linalg.norm(points[9] - points[0])
        for points in present_hands
    ]

    scale = max(float(np.mean(palm_sizes)), 1e-6)

    features = []

    for label in ("Left", "Right"):
        points = hand_slots[label]

        if points is None:
            features.extend(np.zeros(63, dtype=np.float32))
            continue

        normalized = (points - center) / scale
        features.extend(normalized.flatten())

    # Presence flags: Left hand, Right hand.
    presence = [
        1.0 if hand_slots["Left"] is not None else 0.0,
        1.0 if hand_slots["Right"] is not None else 0.0
    ]

    features.extend(presence)

    return np.asarray(features, dtype=np.float32)

