"""Parity table: per model and engine, identical transcripts, word edits
(raw and normalized) against the same-backend reference, and for every
miss whether the reference's own CPU and Vulkan disagree on that word."""
import os, re, sys, difflib
refd, out, kernels, devs, clips = sys.argv[1:6]
models = sys.argv[6:]
kernels = kernels.split(); devs = devs.split()
clips = [os.path.basename(c)[:-4] for c in clips.split()]

def load(p):
    text, words = '', []
    if not os.path.exists(p):
        return None, None
    for l in open(p):
        f = l.rstrip('\n').split('\t')
        if f[0] == 'text':
            text = f[1] if len(f) > 1 else ''
        elif f[0] == 'word' and len(f) >= 4:
            words.append((int(f[1]), int(f[2]), f[3]))
    if not text and words:
        # Older runs lost the text line; it is the words joined (checked
        # on every reference file).
        text = ' '.join(w[2] for w in words)
    return text, words

def norm(ws):
    t = [re.sub(r"[^\w']", '', w.lower()) for w in ws]
    return [w for w in t if w]

def edits(a, b):
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return [(op, i1, i2, j1, j2) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != 'equal']

for m in models:
    print('## %s' % m)
    engines = [('cpu', k) for k in kernels if 'cpu' in devs] + ([('vulkan', 'vulkan')] if 'vulkan' in devs else [])
    for dev, eng in engines:
        same = tot = raw = nrm = refw = tmis = 0
        misses = []
        for n in clips:
            rt, rw = load(os.path.join(refd, 'ref-%s.%s.%s.w' % (dev, m, n)))
            vt, vw = load(os.path.join(out, 'vox-%s.%s.%s.w' % (eng, m, n)))
            if rt is None or vt is None:
                continue
            ot, ow = load(os.path.join(refd, 'ref-%s.%s.%s.w' % ('vulkan' if dev == 'cpu' else 'cpu', m, n)))
            tot += 1
            ra, va = rt.split(), vt.split()
            refw += len(ra)
            if rt == vt:
                same += 1
            e = edits(ra, va)
            raw += sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in e)
            nrm += sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in edits(norm(ra), norm(va)))
            if rw and vw and [w[2] for w in rw] == [w[2] for w in vw]:
                tmis += sum(1 for x, y in zip(rw, vw) if x[:2] != y[:2])
            if e:
                oa = ot.split() if ot is not None else []
                for _, i1, i2, j1, j2 in e:
                    # Does the other reference backend agree with us here?
                    ctx = ' '.join(va[max(0, j1 - 2):j2 + 2])
                    other = 'ref-other=ours' if ctx and ctx in ' '.join(oa) and ' '.join(ra[max(0, i1 - 2):i2 + 2]) not in ' '.join(oa) else ''
                    misses.append('    %s: R[%s] V[%s] %s' % (n, ' '.join(ra[i1:i2]), ' '.join(va[j1:j2]), other))
        print('%-8s identical %d/%d  word edits raw %d/%d (%.2f%%) norm %d  timing mismatches (same words) %d' % (eng, same, tot, raw, refw, 100.0 * raw / max(refw, 1), nrm, tmis))
        for l in misses:
            print(l)
