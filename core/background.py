import numpy as np
import cv2
import os

from config import BACKGROUND_CAPTURE_FRAMES


class BackgroundManager:
    def __init__(self):
        self.background_path = "assets/background.jpg"
        self.background = (
            cv2.imread(self.background_path)
            if os.path.exists(self.background_path)
            else None
        )
        self.frames = []
        self.capturing = False

    def start_capture(self):
        self.frames = []
        self.capturing = True

    def update(self, frame):
        if not self.capturing:
            return False

        self.frames.append(frame.copy())

        if len(self.frames) >= BACKGROUND_CAPTURE_FRAMES:
            self.background = np.median(
                self.frames,
                axis=0
            ).astype(np.uint8)
            cv2.imwrite(self.background_path, self.background)

            self.frames = []
            self.capturing = False

            return True

        return False

    def get_background(self):
        return self.background

    def is_ready(self):
        return self.background is not None