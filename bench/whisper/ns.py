"""The no-speech rule's effect: for each set and model, every clip whose
output under the engine's default (OpenAI's start-of-transcript row)
differs from whisper.cpp's rule, with whisper-rs's output and the
no-speech probabilities both ways.  usage: ns.py [SET...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmp_lib import runs

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'parity')


def attempts(path):
    out, cur = {}, None
    for line in open(path, encoding='utf-8', errors='replace'):
        if line.startswith('## ') and line.split()[2] == 'run':
            cur = line.split()[1]
            out[cur] = []
        elif cur and line.startswith('attempt '):
            f = line.split()
            kv = dict(zip(f[1::2], f[2::2]))
            out[cur].append(kv)
    return out


def short(segs, n=110):
    t = ' | '.join(s.split(None, 3)[3] if s.startswith('seg ') and len(s.split(None, 3)) > 3 else s for s in segs)
    return (t[:n] + '...') if len(t) > n else t


def main():
    sets = sys.argv[1:] or sorted(os.listdir(os.path.join(R, 'ns')))
    tot = {'clips': 0, 'changed': 0}
    for st in sets:
        d = os.path.join(R, 'ns', st)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.startswith('def.cpu.'):
                continue
            m = f[len('def.cpu.'):-4]
            dp, cp, rp = os.path.join(d, f), os.path.join(d, f'cpp.cpu.{m}.txt'), os.path.join(R, st, f'ref.cpu.{m}.txt')
            if not os.path.exists(cp):
                continue
            D, C = runs(dp), runs(cp)
            Rf = runs(rp) if os.path.exists(rp) else {}
            A, AC = attempts(dp), attempts(cp)
            keys = [k for k in D if k in C]
            changed = [k for k in keys if D[k]['segs'] != C[k]['segs']]
            cpp_ref = sum(1 for k in keys if k in Rf and C[k]['segs'] == Rf[k]['segs'])
            def_ref = sum(1 for k in keys if k in Rf and D[k]['segs'] == Rf[k]['segs'])
            tot['clips'] += len(keys); tot['changed'] += len(changed)
            print(f'{st} {m}: changed by the rule {len(changed)}/{len(keys)}; whisper-rs = cpp rule {cpp_ref}/{len(keys)}, = default {def_ref}/{len(keys)}')
            for k in changed:
                clip = k[0]
                print(f'  {clip}')
                if k in Rf:
                    print(f'    whisper-rs: {short(Rf[k]["segs"])}')
                print(f'    cpp rule  : {short(C[k]["segs"])}')
                print(f'    default   : {short(D[k]["segs"])}')
                for name, at in (('default', A.get(clip, [])), ('cpp rule', AC.get(clip, []))):
                    desc = '; '.join(f"seek {a['seek']} T{a['t']} sot {a['sot']} row0 {a['row0']} avg_lp {a['avg_logprob']} kept {a['kept']}" for a in at)
                    print(f'    attempts ({name}): {desc}')
    print(f"TOTAL changed {tot['changed']}/{tot['clips']}")


if __name__ == "__main__":
    main()
