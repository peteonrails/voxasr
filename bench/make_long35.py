"""Build bench/long35.wav: the three fixtures with 0.5 s of silence after
each, repeated three times (about 36 s of 16 kHz mono s16)."""
import wave
FIX = [
    "/home/pete/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad/speech_hello.wav",
    "/home/pete/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad/speech_long.wav",
    "/home/pete/Work/rattle-src/fixtures/hello16k.wav",
]
pcm = b""
for _ in range(3):
    for f in FIX:
        w = wave.open(f)
        pcm += w.readframes(w.getnframes()) + b"\0\0" * 8000
o = wave.open("/home/pete/Work/rattle-src/voxasr/bench/long35.wav", "wb")
o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000)
o.writeframes(pcm); o.close()
print(len(pcm) / 32000, "s")
