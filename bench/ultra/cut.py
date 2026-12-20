"""cut.py IN OUT START_S END_S  (16 kHz mono s16 wav; END_S may be 'end')"""
import sys, wave
i, o, a, b = sys.argv[1:5]
w = wave.open(i, 'rb'); n = w.getnframes(); sr = w.getframerate()
data = w.readframes(n)
s = int(round(float(a) * sr)); e = n if b == 'end' else int(round(float(b) * sr))
out = wave.open(o, 'wb'); out.setnchannels(1); out.setsampwidth(2); out.setframerate(sr)
out.writeframes(data[2*s:2*e]); out.close()
