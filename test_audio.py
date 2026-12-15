from core.audio import AudioManager

audio = AudioManager()

print("Audio enabled:", audio.enabled)

audio.close()