"""Whisper speed: the engine against whisper-rs (whisperref), interleaved,
one exclusive bench-lock hold per measurement (one model, one backend, one
round, the clip list), shared lock never held across a sweep.

usage: python3 -I speed.py OUT MODEL BACKEND [ROUNDS] [RUNS]
  steady: each tool runs every clip RUNS times on one state in one process;
          the median of runs 2.. per clip, then the median over rounds.
  e2e:    a fresh process per clip (start, load, first call), wall time.
Writes OUT/<backend>.<model>.txt (a table) and raw logs beside it."""
import os, re, subprocess, sys, time, statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCK = '/home/pete/Work/rattle-src/bench.lock'
MD = os.path.expanduser('~/.local/share/voxtype/models')
FIX = os.path.expanduser('~/Work/voxtype/tests/fixtures/vad')
AUD = os.path.join(ROOT, 'models-cache/audio')
CLIPS = [f'{FIX}/speech_long.wav', os.path.expanduser('~/Work/rattle-src/fixtures/hello16k.wav'),
         f'{AUD}/corpus/c0_ES2004b_120_8.wav', f'{AUD}/corpus/c1_IS1009a_300_14.wav',
         f'{AUD}/corpus/c5_cadba_60_18.wav', f'{AUD}/corpus/c2_TS3003a_600_22.wav',
         f'{AUD}/corpus/c3_EN2002b_400_30.wav', f'{ROOT}/bench/long35.wav']
E2E = CLIPS[:1] + CLIPS[3:4] + CLIPS[6:7]


def vram():
    try:
        return int(open('/sys/class/drm/card1/device/mem_info_vram_used').read()) >> 20
    except OSError:
        return -1


def load():
    return open('/proc/loadavg').read().split()[0]


def cmd(tool, backend, model, clips, runs):
    m = f'{MD}/ggml-{model}.bin'
    if tool == 'ref':
        exe = os.path.join(ROOT, 'tools/whisperref', 'target-vk' if backend == 'vulkan' else 'target-cpu', 'release/whisperref')
        return [exe, '-t', '4'] + (['--gpu'] if backend == 'vulkan' else []) + ['--runs', str(runs), m] + clips
    exe = os.environ.get('NAT', os.path.join(ROOT, 'target-dev/release/voxasr'))
    return [exe, 'whisper', '--device', backend, '-t', '4', '--runs', str(runs), m] + clips


def run_locked(argv, log):
    """Run argv under the exclusive lock; the wall time is taken inside
    the lock (the wait for it is not counted)."""
    timed = ['bash', '-c', 's=$(date +%s%N); "$@"; r=$?; e=$(date +%s%N); echo "E2E_NS $((e - s))"; exit $r', '_'] + argv
    r = subprocess.run(['flock', '-x', '-o', LOCK] + timed, capture_output=True, text=True)
    wall = 0.0
    for line in r.stdout.splitlines():
        if line.startswith('E2E_NS '):
            wall = int(line.split()[1]) / 1e9
    log.write(f'$ {" ".join(argv)}\n{r.stdout}\n')
    return r.stdout, wall


def parse(out):
    res = {}
    cur = None
    for line in out.splitlines():
        m = re.match(r'## (\S+) run (\d+) ms ([\d.]+)', line)
        if m:
            cur = m.group(1)
            res.setdefault(cur, {'ms': [], 'text': None})
            res[cur]['ms'].append(float(m.group(3)))
        elif line.startswith('text ') and cur:
            res[cur]['text'] = line[5:]
    return res


def main():
    out, model, backend = sys.argv[1:4]
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    runs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, f'{backend}.{model}.log'), 'w')
    steady = {t: {} for t in ('ref', 'nat')}
    texts = {t: {} for t in ('ref', 'nat')}
    e2e = {t: {} for t in ('ref', 'nat')}
    notes = []
    for r in range(rounds):
        for tool in (('ref', 'nat') if r % 2 == 0 else ('nat', 'ref')):
            note = f'{tool} r{r}: load {load()} vram {vram()} MiB'
            o, _ = run_locked(cmd(tool, backend, model, CLIPS, runs), log)
            for clip, v in parse(o).items():
                steady[tool].setdefault(clip, []).append(statistics.median(v['ms'][1:] or v['ms']))
                texts[tool][clip] = v['text']
            notes.append(note)
            time.sleep(2)
        for clip in E2E:
            for tool in (('ref', 'nat') if r % 2 == 0 else ('nat', 'ref')):
                _, wall = run_locked(cmd(tool, backend, model, [clip], 1), log)
                e2e[tool].setdefault(os.path.basename(clip), []).append(wall * 1000)
                time.sleep(2)
    lines = [f'{model} {backend}: steady = median of runs 2..{runs} per process, median of {rounds} rounds; e2e = fresh process wall, median of {rounds}',
             f'{"clip":<26} {"ref st":>9} {"nat st":>9} {"ratio":>6} | {"ref e2e":>8} {"nat e2e":>8} {"ratio":>6} | text']
    rs, ns = [], []
    for clip in steady['ref']:
        a = statistics.median(steady['ref'][clip]); b = statistics.median(steady['nat'].get(clip, [float('nan')]))
        rs.append(a); ns.append(b)
        e = ''
        if clip in e2e['ref']:
            ea = statistics.median(e2e['ref'][clip]); eb = statistics.median(e2e['nat'][clip])
            e = f'{ea:8.0f} {eb:8.0f} {eb / ea:6.2f}'
        else:
            e = f'{"":8} {"":8} {"":6}'
        same = 'yes' if texts['ref'].get(clip) == texts['nat'].get(clip) else 'NO'
        lines.append(f'{clip:<26} {a:9.1f} {b:9.1f} {b / a:6.2f} | {e} | {same}')
    lines.append(f'{"sum":<26} {sum(rs):9.1f} {sum(ns):9.1f} {sum(ns) / sum(rs):6.2f}')
    lines += notes
    open(os.path.join(out, f'{backend}.{model}.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


main()
