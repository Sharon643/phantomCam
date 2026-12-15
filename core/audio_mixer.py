import threading
import numpy as np
import sounddevice as sd
import soundfile as sf

from pathlib import Path

from config import (
    MIC_DEVICE,
    CABLE_DEVICE,
    AUDIO_SAMPLE_RATE,
    AUDIO_BLOCK_SIZE,
    MIC_VOLUME,
    SFX_VOLUME
)


class AudioMixer:
    def __init__(self):
        self.stream = None
        self.enabled = False

        self.mic_volume = MIC_VOLUME
        self.sfx_volume = SFX_VOLUME

        self.sounds = {}
        self.active_sounds = []
        self.callback_count = 0

        self.lock = threading.Lock()

        self.load_sounds()

    def load_sounds(self):
        asset_dir = Path("assets/sounds")

        sound_files = {
            "SHUNPO": "shunpo.wav",
            "GENJUTSU": "genjutsu.wav",
            "SHUNPO_REAPPEAR": "shunpo.wav",
            "GENJUTSU_REAPPEAR": "genjutsu.wav"
        }

        for name, filename in sound_files.items():
            path = asset_dir / filename

            if not path.exists():
                print(f"Missing audio: {filename}")
                continue

            data, sample_rate = sf.read(
                path,
                dtype="float32",
                always_2d=True
            )

            # Resample to mixer sample rate
            if sample_rate != AUDIO_SAMPLE_RATE:
                data = self.resample(
                    data,
                    sample_rate,
                    AUDIO_SAMPLE_RATE
                )

            # Convert to stereo
            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)
            elif data.shape[1] > 2:
                data = data[:, :2]

            self.sounds[name] = data

        print(f"Mixer loaded {len(self.sounds)} sounds")

    def resample(self, data, old_rate, new_rate):
        old_length = len(data)
        new_length = round(
            old_length * new_rate / old_rate
        )

        old_positions = np.arange(old_length)

        new_positions = np.linspace(
            0,
            old_length - 1,
            new_length
        )

        channels = []

        for channel in range(data.shape[1]):
            channels.append(
                np.interp(
                    new_positions,
                    old_positions,
                    data[:, channel]
                )
            )

        return np.stack(
            channels,
            axis=1
        ).astype(np.float32)

    def callback(
        self,
        indata,
        outdata,
        frames,
        time_info,
        status
    ):
        # Microphone signal
        mixed = np.repeat(
            indata,
            2,
            axis=1
        ) * self.mic_volume

        # Mix active sound effects
        with self.lock:
            remaining = []

            for sound in self.active_sounds:
                data = sound["data"]
                position = sound["position"]

                end = min(
                    position + frames,
                    len(data)
                )

                chunk = data[position:end]
                length = len(chunk)

                mixed[:length] += (
                    chunk * self.sfx_volume
                )

                sound["position"] = end

                if end < len(data):
                    remaining.append(sound)

            self.active_sounds = remaining

        # Prevent digital clipping beyond valid range
        outdata[:] = np.clip(mixed, -1.0, 1.0)
        self.callback_count += 1

        if self.callback_count % 100 == 0:
            mic_peak = np.max(np.abs(indata))
            output_peak = np.max(np.abs(outdata))

            print(
                f"Audio callback: {self.callback_count} | "
                f"Mic: {mic_peak:.4f} | "
                f"Output: {output_peak:.4f} | "
                f"Status: {status}"
            )

    def start(self):
        if self.enabled:
            return True

        try:
            self.stream = sd.Stream(
                device=(MIC_DEVICE, CABLE_DEVICE),
                samplerate=AUDIO_SAMPLE_RATE,
                blocksize=AUDIO_BLOCK_SIZE,
                channels=(1, 2),
                dtype="float32",
                callback=self.callback
            )
            for device_id in (MIC_DEVICE, CABLE_DEVICE):
                device = sd.query_devices(device_id)
                api = sd.query_hostapis(device["hostapi"])

                print(f"Device: {device['name']}")
                print(f"Host API: {api['name']}")

            self.stream.start()
            self.enabled = True

            print("Virtual audio mixer started")
            return True

        except Exception as error:
            print(f"Audio mixer error: {error}")

            if self.stream is not None:
                self.stream.close()
                self.stream = None

            return False

    def play(self, name):
        if not self.enabled:
            print("Mixer is disabled")
            return

        data = self.sounds.get(name)

        if data is None:
            print(f"Sound not found: {name}")
            return

        with self.lock:
            self.active_sounds.append({
                "data": data,
                "position": 0
            })

        print(f"Queued audio: {name} | Shape: {data.shape}")

    def stop_all(self):
        with self.lock:
            self.active_sounds.clear()

    def set_mic_volume(self, volume):
        self.mic_volume = max(0.0, min(1.0, volume))

    def set_sfx_volume(self, volume):
        self.sfx_volume = max(0.0, min(1.0, volume))

    def stop(self):
        self.enabled = False

        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        self.stop_all()

        print("Virtual audio mixer stopped")