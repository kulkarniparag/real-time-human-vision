
from datetime import datetime


class SentenceBuilder:

    def __init__(self):
        self.tokens = []
        self.history = []

    def add_sign(self, text, confidence=0.0, sign_type="word"):

        if not text:
            return False

        text = text.strip().upper()

        if not text:
            return False

        self.tokens.append(text)

        self.history.append({
            "text": text,
            "confidence": confidence,
            "type": sign_type,
            "time": datetime.now().isoformat()
        })

        return True

    def add_space(self):
        if self.tokens and self.tokens[-1] != " ":
            self.tokens.append(" ")

    def backspace(self):
        if self.tokens:
            self.tokens.pop()

    def clear(self):
        self.tokens.clear()
        self.history.clear()

    def get_text(self):
        return "".join(self.tokens)

    def get_history(self):
        return self.history.copy()
