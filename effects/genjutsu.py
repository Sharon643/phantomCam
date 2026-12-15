import cv2
import numpy as np
import time

from effects.particles import CrowParticle
from effects.sprite import CrowSprite


class GenjutsuEffect:
    def __init__(self, duration=1.8, crow_count=45):
        self.duration = duration
        self.crow_count = crow_count

        self.active = False
        self.crows = []

        self.sprite = CrowSprite()

    def start(self, frame, mask):
        self.person = frame.astype(np.float32)
        self.mask = mask.astype(np.float32)

        self.crows = []

        ys, xs = np.where(mask > 0.5)

        if len(xs) > 0:
            indices = np.random.choice(
                len(xs),
                self.crow_count,
                replace=True
            )

            for index in indices:
                self.crows.append(
                    CrowParticle(xs[index], ys[index])
                )

        h, w = mask.shape

        # Generate an irregular dissolution pattern
        noise = np.random.rand(
            max(1, h // 12),
            max(1, w // 12)
        ).astype(np.float32)

        self.noise = cv2.resize(
            noise,
            (w, h),
            interpolation=cv2.INTER_LINEAR
        )

        self.start_time = time.monotonic()
        self.last_time = self.start_time
        self.active = True

    def render(self, background):
        now = time.monotonic()

        elapsed = now - self.start_time
        dt = now - self.last_time

        self.last_time = now

        progress = min(
            elapsed / self.duration,
            1.0
        )

        if progress >= 1:
            self.active = False
            return background.copy()

        # Dissolve the body during the first
        # half of the animation
        dissolve = min(elapsed / 1.2, 1.0)

        remaining = np.clip(
            (self.noise - dissolve * 1.1) * 15,
            0,
            1
        )

        if dissolve >= 1:
            remaining[:] = 0

        alpha = self.mask * remaining
        alpha = alpha[:, :, None]

        output = (
            self.person * alpha
            + background.astype(np.float32) * (1 - alpha)
        )

        output = np.clip(
            output, 0, 255
        ).astype(np.uint8)

        # Animate the flock
        overlay = output.copy()

        particle_dt = dt * (1.8 / self.duration)

        for crow in self.crows:
            crow.update(particle_dt)

        # Distant crows rendered first
        sorted_crows = sorted(
            self.crows,
            key=lambda crow: crow.depth
        )

        for crow in sorted_crows:
            crow.draw(overlay, self.sprite)

        # Fade remaining crows near the end
        opacity = min(1.0, (1 - progress) * 5)

        output = cv2.addWeighted(
            overlay,
            opacity,
            output,
            1 - opacity,
            0
        )

        return output