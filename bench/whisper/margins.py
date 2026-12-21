"""Near-tie check for clips where the engine and whisper-rs disagree.

usage: python3 -I margins.py MODEL BACKEND CLIP.wav [extra args for both tools]
Runs whisperref --tokens and voxasr whisper --tokens --trace on the clip
(each under the shared bench lock), finds the first token where the two
transcripts part, and prints the engine's log-probability margin there
(top-1 minus top-2) and whether whisper-rs took the engine's second choice.
Assumes the greedy temperature-0 decode was kept (trace steps at t 0.0)."""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCK = '/home/pete/Work/rattle-src/bench.lock'
MD = os.path.expanduser('~/.local/share/voxtype/models')


def run(argv):
    return subprocess.run(['flock', '-s', '-o', LOCK, 'nice'] + argv, capture_output=True, text=True).stdout


def tokens(out):
    t = []
    for line in out.splitlines():
        if line.startswith('tok '):
            t.append(int(line.split()[1]))
    return t


def main():
    model, backend, clip = sys.argv[1:4]
    extra = sys.argv[4:]
    m = f'{MD}/ggml-{model}.bin'
    refexe = os.path.join(ROOT, 'tools/whisperref', 'target-vk' if backend == 'vulkan' else 'target-cpu', 'release/whisperref')
    ref = run([refexe, '-t', '4', '--tokens'] + (['--gpu'] if backend == 'vulkan' else []) + extra + [m, clip])
    nat = run([os.environ.get('NAT', os.path.join(ROOT, 'target-dev/release/voxasr')), 'whisper', '--device', backend, '-t', '4', '--tokens', '--trace'] + extra + [m, clip])
    rt, nt = tokens(ref), tokens(nat)
    steps = [l.split() for l in nat.splitlines() if l.startswith('step ') and l.split()[4] == '0.0' and l.split()[8] == '0']
    k = 0
    while k < min(len(rt), len(nt)) and rt[k] == nt[k]:
        k += 1
    name = os.path.basename(clip)
    if k == len(rt) == len(nt):
        print(f'{model} {backend} {name}: same tokens')
        return
    # Match output tokens to steps in order (steps whose token a window's
    # end cut off, or a rejected temperature's, are skipped).
    at = None
    j = 0
    for si, st in enumerate(steps):
        if j < len(nt) and int(st[10]) == nt[j]:
            if j == k:
                at = si
                break
            j += 1
    if at is not None:
        s = steps[at]
        top1, lp1, top2, lp2 = int(s[12]), float(s[13]), int(s[14]), float(s[15])
        rtok = rt[k] if k < len(rt) else None
        second = 'yes' if rtok == top2 else 'no'
        ts, tx = float(s[17]), float(s[18])
        print(f'{model} {backend} {name}: part at token {k}: whisper-rs {rtok}, engine {nt[k] if k < len(nt) else None}; '
              f'engine top-2 {top1} {lp1:.4f} / {top2} {lp2:.4f}, margin {lp1 - lp2:.4f} (p ratio {pow(2.718281828, lp1 - lp2):.3f}); whisper-rs took engine\'s 2nd: {second}; '
              f'timestamp rule: log sum p(ts) {ts:.4f} vs best text {tx:.4f} (margin {abs(ts - tx):.4f})')
    else:
        print(f'{model} {backend} {name}: part at token {k} (no greedy t=0 step produced it: a temperature fallback)')


main()
