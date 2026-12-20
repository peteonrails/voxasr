"""Word edit distance between transcript sets.
usage: wdiff.py DIR A_PATTERN B_PATTERN [clip...]
Patterns use {m} for nothing and {n} for the clip name, e.g.
  wdiff.py bench/cohere/ref ref-cpu.parakeet-ultra-Q8_0.{n}.txt ref-cpu.parakeet-ultra-Q4_K_M.{n}.txt
Prints per-clip word edits (raw words, and lowercased without punctuation)
and the totals over the reference (A) word count."""
import os
import re
import sys


def words(path, norm):
    t = open(path).read().split()
    if norm:
        t = [re.sub(r"[^\w']", "", w.lower()) for w in t]
        t = [w for w in t if w]
    return t


def dist(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


d, pa, pb = sys.argv[1:4]
clips = sys.argv[4:]
if not clips:
    rx = re.compile("^" + re.escape(pa).replace(re.escape("{n}"), "(.+)") + "$")
    clips = sorted(m.group(1) for m in (rx.match(f) for f in os.listdir(d)) if m)
tot = [0, 0, 0, 0]
for n in clips:
    fa, fb = os.path.join(d, pa.format(n=n)), os.path.join(d, pb.format(n=n))
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    raw = dist(words(fa, False), words(fb, False))
    nrm = dist(words(fa, True), words(fb, True))
    tot[0] += raw
    tot[1] += len(words(fa, False))
    tot[2] += nrm
    tot[3] += len(words(fa, True))
    print(f"{n:24s} raw {raw:3d}  norm {nrm:3d}")
print(f"TOTAL raw {tot[0]}/{tot[1]} ({100.0 * tot[0] / max(tot[1], 1):.2f}%)  norm {tot[2]}/{tot[3]} ({100.0 * tot[2] / max(tot[3], 1):.2f}%)")
