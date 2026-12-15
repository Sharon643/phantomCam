import cv2
import numpy as np

from effects.shunpo import ShunpoEffect
from effects.genjutsu import GenjutsuEffect
from effects.reappear import ReappearEffect
from core.audio import AudioManager
from core.audio_mixer import AudioMixer


class EffectsEngine:
    def __init__(self):
        self.invisible = False
        self.active_ability = None

        self.audio = AudioManager()
        self.mixer = AudioMixer()
        self.mixer.start()

        self.shunpo = ShunpoEffect(
            duration=0.35
        )

        self.genjutsu = GenjutsuEffect(
            duration=self.audio.get_duration(
                "GENJUTSU", default=1.8
            )
        )

        self.reappear = ReappearEffect(
            self.genjutsu.sprite
        )

    def play_sound(self, name):
        self.stop_sounds()

        # Temporarily disable local playback
        # self.audio.play(name)

        print(f"Sending to virtual mic: {name}")
        print(f"Mixer enabled: {self.mixer.enabled}")

        self.mixer.play(name)


    def stop_sounds(self):
        self.audio.stop_all()
        self.mixer.stop_all()

    def trigger(self, ability, frame=None, mask=None):
        if ability == "REAPPEAR":
            if frame is None or mask is None:
                self.reset()
                return

            if not self.invisible or self.reappear.active:
                return

            self.shunpo.active = False
            self.genjutsu.active = False

            self.reappear.start(
                self.active_ability,
                frame,
                self.refine_mask(mask)
            )
            sound_name = f"{self.active_ability}_REAPPEAR"

            self.reappear.duration = (
                0.35
                if self.active_ability == "SHUNPO"
                else self.audio.get_duration(
                    sound_name, default=1.8
                )
            )

            self.play_sound(sound_name)

            return

        if self.invisible or self.reappear.active:
            return

        if frame is None or mask is None:
            return

        mask = self.refine_mask(mask)

        if ability == "SHUNPO":
            self.shunpo.start(frame, mask)

        elif ability == "GENJUTSU":
            self.genjutsu.start(frame, mask)

        else:
            return

        self.invisible = True
        self.active_ability = ability
        self.play_sound(ability)

    def reset(self):
        self.shunpo.active = False
        self.genjutsu.active = False
        self.reappear.active = False
        self.stop_sounds()

        self.invisible = False
        self.active_ability = None

    def refine_mask(self, mask):
        mask = (mask > 0.4).astype(np.uint8)

        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.dilate(
            mask, kernel, iterations=1
        )

        mask = cv2.GaussianBlur(
            mask.astype(np.float32),
            (7, 7), 0
        )

        return np.clip(mask, 0, 1)

    def render(self, frame, mask, background):
        if background is None:
            return frame.copy()

        if background.shape != frame.shape:
            background = cv2.resize(
                background,
                (frame.shape[1], frame.shape[0])
            )

        if self.reappear.active:
            if mask is None:
                mask = self.reappear.mask
            else:
                mask = self.refine_mask(mask)

            output = self.reappear.render(
                frame, mask, background
            )

            if not self.reappear.active:
                self.reset()

            return output

        if not self.invisible:
            return frame.copy()

        if self.shunpo.active:
            return self.shunpo.render(background)

        if self.genjutsu.active:
            return self.genjutsu.render(background)

        return background.copy()
    
    def close(self):
        self.mixer.stop()
        self.audio.close()