import time
from collections import deque

BUFFER_SIZE = 5
CONFIRM_THRESHOLD = 3
COOLDOWN_SECONDS = 10


class TemporalConfirm:
    def __init__(self):
        self.buffer = deque(maxlen=BUFFER_SIZE)
        self.last_saved = {}

    def update(self, plate_text):
        if not plate_text:
            return None

        self.buffer.append(plate_text)
        count = self.buffer.count(plate_text)

        if count >= CONFIRM_THRESHOLD:
            now = time.time()
            last = self.last_saved.get(plate_text, 0)
            if now - last > COOLDOWN_SECONDS:
                self.last_saved[plate_text] = now
                return plate_text

        return None

    def reset(self):
        self.buffer.clear()
