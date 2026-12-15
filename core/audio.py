import pygame
from pathlib import Path


class AudioManager:
    def __init__(self, asset_dir="assets/sounds"):
        self.enabled = True
        self.volume = 0.7
        self.sounds = {}

        try:
            pygame.mixer.init(
                frequency=44100,
                size=-16,
                channels=2,
                buffer=512
            )
        except pygame.error as error:
            print(f"Audio initialization failed: {error}")
            self.enabled = False
            return

        sound_files = {
            "SHUNPO": "shunpo.wav",
            "GENJUTSU": "genjutsu.wav",
            "SHUNPO_REAPPEAR": "shunpo.wav",
            "GENJUTSU_REAPPEAR": "genjutsu.wav"
        }

        for name, filename in sound_files.items():
            path = Path(asset_dir) / filename

            if not path.exists():
                print(f"Missing sound: {filename}")
                continue

            try:
                sound = pygame.mixer.Sound(str(path))
                sound.set_volume(self.volume)
                self.sounds[name] = sound

            except pygame.error as error:
                print(f"Failed to load {filename}: {error}")

        print(f"Loaded {len(self.sounds)} sound effects")

    def get_duration(self, name, default=1.0):
        sound = self.sounds.get(name)

        if sound is None:
            return default

        return sound.get_length()

    def play(self, name):
        if not self.enabled:
            return

        sound = self.sounds.get(name)

        if sound is not None:
            sound.play()

    def set_volume(self, volume):
        self.volume = max(0.0, min(1.0, volume))

        for sound in self.sounds.values():
            sound.set_volume(self.volume)

    def mute(self):
        self.enabled = False
        self.stop_all()

    def unmute(self):
        self.enabled = pygame.mixer.get_init() is not None

    def stop_all(self):
        if pygame.mixer.get_init():
            pygame.mixer.stop()

    def close(self):
        if pygame.mixer.get_init():
            pygame.mixer.quit()