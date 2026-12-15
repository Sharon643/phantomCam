import cv2
import numpy as np
import time


class ShunpoEffect:
    def __init__(self, duration=0.22):
        self.duration = duration
        self.active = False
        self.start_time = 0

    def start(self, frame, mask):
        self.person = frame.astype(np.float32)
        self.mask = mask.astype(np.float32)

        self.start_time = time.monotonic()
        self.active = True

        ys, xs = np.where(mask > 0.5)

        if len(xs) > 0:
            self.bounds = (
                xs.min(), ys.min(),
                xs.max(), ys.max()
            )
        else:
            h, w = frame.shape[:2]
            self.bounds = (w//3, h//4, 2*w//3, 3*h//4)

    def render(self, background):
        elapsed = time.monotonic() - self.start_time
        progress = min(elapsed / self.duration, 1.0)

        if progress >= 1:
            self.active = False
            return background.copy()

        h, w = background.shape[:2]

        # Rapid horizontal acceleration
        displacement = int(w * 0.45 * progress**2)

        matrix = np.float32([
            [1, 0, displacement],
            [0, 1, 0]
        ])

        # Premultiplied foreground
        foreground = self.person * self.mask[:, :, None]

        shifted = cv2.warpAffine(
            foreground, matrix, (w, h)
        )

        shifted_mask = cv2.warpAffine(
            self.mask, matrix, (w, h)
        )

        # Horizontal motion blur
        blur_size = max(3, int(65 * progress))
        kernel = np.ones(
            (1, blur_size), dtype=np.float32
        ) / blur_size

        shifted = cv2.filter2D(shifted, -1, kernel)

        shifted_mask = cv2.filter2D(
            shifted_mask, -1, kernel
        )

        opacity = (1 - progress)**1.5

        alpha = shifted_mask[:, :, None] * opacity

        output = (
            background.astype(np.float32) * (1 - alpha)
            + shifted * opacity
        )

        # Fading afterimage
        ghost_alpha = (
            self.mask[:, :, None]
            * 0.25 * (1 - progress)
        )

        output = (
            output * (1 - ghost_alpha)
            + self.person * ghost_alpha
        )

        output = np.clip(output, 0, 255).astype(np.uint8)

        return self.draw_speed_lines(output, progress)

    def draw_speed_lines(self, frame, progress):
        overlay = frame.copy()

        x1, y1, x2, y2 = self.bounds
        rng = np.random.default_rng(42)

        for _ in range(35):
            x = int(rng.integers(x1, x2 + 1))
            y = int(rng.integers(y1, y2 + 1))

            length = int(rng.integers(30, 180))
            offset = int(progress * 150)

            color = (
                (20, 20, 20)
                if rng.random() > 0.25
                else (230, 230, 230)
            )

            cv2.line(
                overlay,
                (x + offset, y),
                (x + offset - length, y),
                color,
                int(rng.integers(1, 4))
            )

        strength = np.sin(np.pi * progress) * 0.85

        return cv2.addWeighted(
            overlay, strength,
            frame, 1 - strength,
            0
        )