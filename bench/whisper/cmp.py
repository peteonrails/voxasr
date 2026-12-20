"""Compare whisperref (ref.*) and voxasr whisper (nat.*) outputs in a dir.
usage: cmp.py DIR [TAG...]   (TAG = backend.model; default: every pair)
Per clip and run: 'same' when every seg line (times and text) matches."""
import os, sys

def runs(path):
    out, cur = {}, None
    for line in open(path, encoding='utf-8', errors='replace'):
        line = line.rstrip('\n')
        if line.startswith('## '):
            f = line.split()
            if f[2] == 'run':
                cur = (f[1], int(f[3]))
                out[cur] = {'segs': [], 'ms': float(f[5]), 'text': ''}
        elif cur and line.startswith('seg '):
            out[cur]['segs'].append(line)
        elif cur and line.startswith('text '):
            out[cur]['text'] = line[5:]
    return out

d = sys.argv[1]
tags = sys.argv[2:] or sorted({f[4:-4] for f in os.listdir(d) if f.startswith('ref.') and f.endswith('.txt')})
tot_same = tot = 0
for tag in tags:
    rp, np_ = os.path.join(d, f'ref.{tag}.txt'), os.path.join(d, f'nat.{tag}.txt')
    if not (os.path.exists(rp) and os.path.exists(np_)):
        continue
    r, n = runs(rp), runs(np_)
    same = 0
    diffs = []
    for k in r:
        if k in n and r[k]['segs'] == n[k]['segs']:
            same += 1
        else:
            diffs.append(k)
    tot_same += same; tot += len(r)
    print(f'{tag}: {same}/{len(r)} identical')
    for k in diffs:
        print(f'  DIFF {k[0]} run {k[1]}')
        print(f'    ref: {r[k]["text"]!r}')
        print(f'    nat: {n.get(k, {}).get("text")!r}')
        if r[k]['text'] == n.get(k, {}).get('text'):
            print(f'    (same text, segment times differ)')
print(f'TOTAL {tot_same}/{tot}')
