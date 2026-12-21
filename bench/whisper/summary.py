"""One table over parity dirs: engine vs whisper-rs per backend, and each
tool's own CPU-vs-Vulkan agreement.  usage: summary.py DIR..."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmp_lib import runs


def agree(a, b):
    if not (os.path.exists(a) and os.path.exists(b)):
        return '-'
    x, y = runs(a), runs(b)
    same = sum(1 for k in x if k in y and x[k]['segs'] == y[k]['segs'])
    return f'{same}/{len(x)}'


print(f'{"dir":<16} {"model":<15} {"cpu nat=ref":>11} {"vk nat=ref":>11} {"ref cpu=vk":>11} {"nat cpu=vk":>11} {"nat vk=ref cpu":>14}')
for d in sys.argv[1:]:
    models = sorted({f.split('.', 2)[2][:-4] for f in os.listdir(d) if f.startswith('ref.') and f.endswith('.txt')})
    for m in models:
        f = lambda t, b: os.path.join(d, f'{t}.{b}.{m}.txt')
        print(f'{os.path.basename(d):<16} {m:<15} {agree(f("ref", "cpu"), f("nat", "cpu")):>11} {agree(f("ref", "vulkan"), f("nat", "vulkan")):>11} '
              f'{agree(f("ref", "cpu"), f("ref", "vulkan")):>11} {agree(f("nat", "cpu"), f("nat", "vulkan")):>11} {agree(f("ref", "cpu"), f("nat", "vulkan")):>14}')
