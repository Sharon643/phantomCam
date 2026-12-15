import cv2
import numpy as np
from pathlib import Path


class CrowSprite:
    def __init__(self, asset_dir="assets/crows"):
        self.frames = []

        for path in sorted(Path(asset_dir).glob("frame_*.png")):
            image = cv2.imread(
                str(path),
                cv2.IMREAD_UNCHANGED
            )

            if image is None or image.ndim != 3 or image.shape[2] != 4:
                raise ValueError(f"Invalid RGBA sprite: {path}")

            self.frames.append(image)

        if not self.frames:
            raise RuntimeError("No crow sprites found")

        print(f"Loaded {len(self.frames)} crow sprites")

    def get_frame(self, age, flap_speed=2.5):
        index = int(
            age * flap_speed * len(self.frames)
        ) % len(self.frames)

        return self.frames[index]

    def draw(
        self,
        canvas,
        x,
        y,
        size,
        age,
        direction=1,
        flap_speed=2.5,
        opacity=1.0
    ):
        sprite = self.get_frame(age, flap_speed)

        if direction < 0:
            sprite = cv2.flip(sprite, 1)

        size = max(1, int(size))

        sprite = cv2.resize(
            sprite,
            (size, size),
            interpolation=cv2.INTER_AREA
        )

        h, w = canvas.shape[:2]

        left = int(x - size / 2)
        top = int(y - size / 2)

        right = left + size
        bottom = top + size

        # Clip sprites at screen boundaries
        x1 = max(0, left)
        y1 = max(0, top)
        x2 = min(w, right)
        y2 = min(h, bottom)

        if x1 >= x2 or y1 >= y2:
            return

        cropped = sprite[
            y1 - top:y2 - top,
            x1 - left:x2 - left
        ]

        foreground = cropped[:, :, :3].astype(np.float32)

        alpha = (
            cropped[:, :, 3:4].astype(np.float32)
            / 255.0
        ) * np.clip(opacity, 0, 1)

        roi = canvas[y1:y2, x1:x2]

        blended = (
            foreground * alpha
            + roi.astype(np.float32) * (1 - alpha)
        )

        canvas[y1:y2, x1:x2] = blended.astype(np.uint8)