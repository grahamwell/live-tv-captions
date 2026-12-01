"""
test_whisper.py - check faster-whisper runs on the GPU and translates.

Usage:
  python test_whisper.py test.wav          # auto-detect language
  python test_whisper.py test.wav fr       # tell it the language
"""
import sys
import time
import wave

import numpy as np
from faster_whisper import WhisperModel

path = sys.argv[1] if len(sys.argv) > 1 else "test.wav"
lang = sys.argv[2] if len(sys.argv) > 2 else None

# Read the WAV ourselves (16 kHz mono 16-bit, as made by the ffmpeg command)
# so faster-whisper doesn't need PyAV to decode it - the same way
# live_subs.py hands it audio.
with wave.open(path, "rb") as w:
    if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
        sys.exit("Expected 16 kHz mono 16-bit WAV - use the ffmpeg command given.")
    audio = np.frombuffer(w.readframes(w.getnframes()), np.int16)
audio = audio.astype(np.float32) / 32768

print("Loading model (the first run downloads about 3 GB)...")
t = time.time()
model = WhisperModel("large-v3", device="cuda", compute_type="float16")
print(f"Model loaded in {time.time() - t:.1f} s")

t = time.time()
segments, info = model.transcribe(audio, language=lang, task="translate",
                                  beam_size=5, vad_filter=True)
print(f"Language: {info.language} ({info.language_probability:.0%} sure), "
      f"audio length {info.duration:.1f} s\n")
for seg in segments:
    print(f"[{seg.start:5.1f} - {seg.end:5.1f}]  {seg.text.strip()}")

elapsed = time.time() - t
print(f"\nTranslated {info.duration:.1f} s of audio in {elapsed:.1f} s "
      f"({info.duration / elapsed:.1f}x real time)")
