"""Agreement between two outputs of the parity format (any tool, any
backend): xcmp.py A.txt B.txt -> identical runs / runs, and the differing clips."""
import sys
sys.path.insert(0, __import__('os').path.dirname(__file__))
from cmp_lib import runs
a, b = runs(sys.argv[1]), runs(sys.argv[2])
same = [k for k in a if k in b and a[k]['segs'] == b[k]['segs']]
print(f'{len(same)}/{len(a)} identical; differ: {", ".join(k[0] for k in a if k not in same)}')
