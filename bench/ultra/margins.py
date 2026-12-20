"""margins.py MODEL KERNELS CLIP.wav REF.w VOX.w
For each word edit between REF and VOX: the smallest top-two token margin
(logits) the engine's CPU decoder had within +-2 frames of the word, on the
segment holding it (cut as the engine's segmenter cuts it). A small margin
marks a near-tie. Needs VOX (voxasr binary) in the environment."""
import os, sys, wave, difflib, subprocess, tempfile
model, kernels, clip, refw, voxw = sys.argv[1:6]
VOX = os.environ['VOX']
LOCK = '/home/pete/Work/rattle-src/bench.lock'

def words(p):
    return [(int(l.split('\t')[1]), int(l.split('\t')[2]), l.rstrip('\n').split('\t')[3]) for l in open(p) if l.startswith('word')]

def run(args, env=None):
    e = dict(os.environ); e.update(env or {})
    return subprocess.run(['flock', '-s', '-o', LOCK, 'nice', VOX] + args, capture_output=True, text=True, env=e)

w = wave.open(clip, 'rb'); n = w.getnframes(); data = w.readframes(n)
cuts = []
if n > 30 * 16000:
    r = run(['--device', 'cpu', '--kernels', kernels, model, clip], {'VOXASR_VAD_DUMP': '1'})
    p = [float(l.split('\t')[2]) for l in r.stdout.splitlines() if l.startswith('vad')]
    s = [x > 0.5 for x in p]
    def runs(v, val):
        out = []; i = 0
        while i < len(v):
            if v[i] == val:
                j = i
                while j < len(v) and v[j] == val: j += 1
                out.append((i, j)); i = j
            else: i += 1
        return out
    for a, b in runs(s, False):
        if a > 0 and b < len(s) and (b - a) * 0.08 < 0.1: s[a:b] = [True] * (b - a)
    for a, b in runs(s, True):
        if (b - a) * 0.08 < 0.1: s[a:b] = [False] * (b - a)
    pauses = [(a, b) for a, b in runs(s, False) if (b - a) * 0.08 >= 0.2]
    st = 0
    while n - st > 480000:
        c = st + 480000
        for a, b in reversed(pauses):
            if b * 1280 <= st + 480000 and (a + b) * 640 > st + 16000:
                c = (a + b) * 640; break
        cuts.append(c); st = c
bounds = [0] + cuts + [n]
R, V = words(refw), words(voxw)
sm = difflib.SequenceMatcher(a=[x[2] for x in R], b=[x[2] for x in V], autojunk=False)
traces = {}
for op, i1, i2, j1, j2 in sm.get_opcodes():
    if op == 'equal': continue
    span = V[j1:j2] or R[i1:i2]
    t0, t1 = span[0][0], span[-1][1]
    seg = max(i for i in range(len(bounds) - 1) if bounds[i] * 1000 // 16000 <= t0)
    if seg not in traces:
        f = tempfile.NamedTemporaryFile(suffix='.wav', delete=False, dir=os.environ.get('TMPD', '.'))
        o = wave.open(f.name, 'wb'); o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000)
        o.writeframes(data[2 * bounds[seg]:2 * bounds[seg + 1]]); o.close()
        r = run(['--device', 'cpu', '--kernels', kernels, model, f.name], {'VOXASR_TRACE_DECODE': '1'})
        os.unlink(f.name)
        st = []
        for l in r.stderr.splitlines():
            if l.startswith('decode t='):
                kv = dict(x.split('=') for x in l.split()[1:])
                st.append((int(kv['t']), float(kv['margin'])))
        traces[seg] = st
    off = bounds[seg] * 1000 // 16000
    f0, f1 = (t0 - off) // 80 - 2, (t1 - off) // 80 + 2
    ms = [m for t, m in traces[seg] if f0 <= t <= f1]
    print('%s %.2fs R[%s] V[%s] min margin %.3f' % (os.path.basename(clip)[:-4], t0 / 1000, ' '.join(x[2] for x in R[i1:i2]), ' '.join(x[2] for x in V[j1:j2]), min(ms) if ms else float('nan')))
