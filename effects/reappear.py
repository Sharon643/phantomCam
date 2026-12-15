import cv2
import numpy as np
import random
import time

from effects.sprite import CrowSprite


class ReappearEffect:
    def __init__(self, sprite):
        self.active = False
        self.sprite = sprite
        self.ability = None
        self.crows = []

    def start(self, ability, frame, mask):
        self.ability = ability

        self.duration = (
            0.25 if ability == "SHUNPO" else 1.8
        )

        self.mask = mask.astype(np.float32)
        self.person = frame.astype(np.float32)

        self.crows = []

        h, w = mask.shape

        if ability == "GENJUTSU":
            ys, xs = np.where(mask > 0.5)

            if len(xs) > 0:
                for _ in range(45):
                    index = random.randrange(len(xs))

                    side = random.choice([-1, 1])

                    start_x = -100 if side == -1 else w + 100
                    start_y = random.uniform(-100, h)

                    self.crows.append({
                        "start_x": start_x,
                        "start_y": start_y,
                        "target_x": xs[index],
                        "target_y": ys[index],
                        "size": random.uniform(45, 110),
                        "phase": random.uniform(0, 2),
                        "direction": -side,
                        "delay": random.uniform(0, 0.25)
                    })

        self.start_time = time.monotonic()
        self.active = True

    def render(self, frame, mask, background):
        elapsed = time.monotonic() - self.start_time

        progress = min(elapsed / self.duration, 1.0)

        if progress >= 1:
            self.active = False
            return frame.copy()

        self.person = frame.astype(np.float32)
        self.mask = mask.astype(np.float32)

        if self.ability == "SHUNPO":
            return self.render_shunpo(background, progress)

        return self.render_genjutsu(background, progress)

    def render_shunpo(self, background, progress):
        h, w = background.shape[:2]

        displacement = int(
            -w * 0.6 * (1 - progress)**3
        )

        matrix = np.float32([
            [1, 0, displacement],
            [0, 1, 0]
        ])

        foreground = self.person * self.mask[:, :, None]

        shifted = cv2.warpAffine(
            foreground, matrix, (w, h)
        )

        shifted_mask = cv2.warpAffine(
            self.mask, matrix, (w, h)
        )

        blur_size = max(
            1, int(65 * (1 - progress))
        )

        kernel = np.ones(
            (1, blur_size), dtype=np.float32
        ) / blur_size

        shifted = cv2.filter2D(shifted, -1, kernel)
        shifted_mask = cv2.filter2D(
            shifted_mask, -1, kernel
        )

        opacity = min(1.0, progress * 2)

        alpha = shifted_mask[:, :, None] * opacity

        output = (
            background.astype(np.float32) * (1 - alpha)
            + shifted * opacity
        )

        return np.clip(output, 0, 255).astype(np.uint8)

    def render_genjutsu(self, background, progress):
        # Gradually reconstruct the body
        reveal = np.clip(
            (progress - 0.35) / 0.65,
            0, 1
        )

        alpha = self.mask[:, :, None] * reveal

        output = (
            self.person * alpha
            + background.astype(np.float32) * (1 - alpha)
        )

        output = np.clip(
            output, 0, 255
        ).astype(np.uint8)

        for crow in self.crows:
            p = np.clip(
                (progress - crow["delay"]) / 0.75,
                0, 1
            )

            if p <= 0 or p >= 1:
                continue

            # Accelerate towards the body
            movement = p**1.5

            x = (
                crow["start_x"] * (1 - movement)
                + crow["target_x"] * movement
            )

            y = (
                crow["start_y"] * (1 - movement)
                + crow["target_y"] * movement
            )

            size = crow["size"] * (1 - p * 0.5)

            opacity = min(
                1.0,
                p * 10,
                (1 - p) * 5
            )

            self.sprite.draw(
                canvas=output,
                x=x,
                y=y,
                size=size,
                age=progress * self.duration + crow["phase"],
                direction=crow["direction"],
                flap_speed=3.0,
                opacity=opacity
            )

        return output