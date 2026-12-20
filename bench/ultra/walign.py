"""walign.py A.w B.w : align word lists (lines 'word\tt0\tt1\ttext'), print diff regions with times."""
import sys, difflib
def load(p):
    out=[]
    for l in open(p):
        f=l.rstrip('\n').split('\t')
        if f[0]=='word' and len(f)>=4: out.append((int(f[1]),int(f[2]),f[3]))
    return out
a,b=load(sys.argv[1]),load(sys.argv[2])
sm=difflib.SequenceMatcher(a=[w[2] for w in a],b=[w[2] for w in b],autojunk=False)
edits=0
for op,i1,i2,j1,j2 in sm.get_opcodes():
    if op=='equal': continue
    edits+=max(i2-i1,j2-j1)
    t=a[i1][0] if i1<len(a) else a[-1][1]
    print('%7.2fs  A: %-40s B: %s'%(t/1000,' '.join(w[2] for w in a[i1:i2]),' '.join(w[2] for w in b[j1:j2])))
print('words A %d B %d edits %d'%(len(a),len(b),edits))
