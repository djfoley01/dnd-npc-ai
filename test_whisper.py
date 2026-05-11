# save this as test_whisper.py
from faster_whisper import WhisperModel

model = WhisperModel("base", device="cpu")

import sounddevice as sd
import numpy as np

print("Recording for 5 seconds... speak now")
audio = sd.rec(int(5 * 16000), samplerate=16000, channels=1, dtype="float32")
sd.wait()
print("Recording done, transcribing...")

audio_data = audio.flatten()
segments, info = model.transcribe(audio_data, beam_size=5)

print("You said:")
for segment in segments:
    print(segment.text)
