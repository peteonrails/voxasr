"""Attempts where the two no-speech rules fall on opposite sides of the
threshold (0.6), and every speech clip whose start-of-transcript value is
over it (kept only by avg_logprob >= -1 or a failed decode).
usage: ns_cross.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ns import attempts  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'parity', 'ns')
NONSPEECH = {'silence5.wav', 'silence_2s.wav', 'white_noise.wav', 'low_noise.wav', 'tone_440hz.wav', 'mixed_tones.wav'}
for st in sorted(os.listdir(R)):
    d = os.path.join(R, st)
    if not os.path.isdir(d):
        continue
    for f in sorted(os.listdir(d)):
        if not f.startswith('def.'):
            continue
        A = attempts(os.path.join(d, f))
        n = sum(len(v) for v in A.values())
        cross = [(c, a) for c, at in A.items() for a in at if (float(a['sot']) > 0.6) != (float(a['row0']) > 0.6)]
        risky = [(c, a) for c, at in A.items() if c not in NONSPEECH for a in at if float(a['sot']) > 0.6]
        print(f'{st} {f[8:-4]}: {n} attempts, {len(cross)} on opposite sides of 0.6; speech attempts with sot > 0.6: {len(risky)}')
        for c, a in risky:
            print(f"    speech {c} seek {a['seek']} T{a['t']}: sot {float(a['sot']):.3f} row0 {float(a['row0']):.3f} avg_logprob {a['avg_logprob']} failed {a['failed']} kept {a['kept']}")
