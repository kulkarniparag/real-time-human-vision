
# ISL interpreter configuration

MAX_HANDS = 2

# Recognition confidence
MIN_CONFIDENCE = 0.75

# A sign must remain stable for this duration
STABLE_SIGN_SECONDS = 0.8

# Delay before accepting the next sign
NEXT_SIGN_DELAY = 1.2

# How long to display the latest recognized sign
WORD_DISPLAY_SECONDS = 2.0

# Alphabet and vocabulary modes
RECOGNITION_MODES = ["alphabet", "words", "both"]

# Initial vocabulary for our development prototype.
# These are target labels, not yet trained predictions.
INITIAL_WORDS = [
    "HELLO",
    "GOODBYE",
    "THANK YOU",
    "PLEASE",
    "SORRY",
    "HELP",
    "YES",
    "NO",
    "WATER",
    "FOOD"
]
