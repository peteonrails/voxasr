"""Parsing of the parity output format."""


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

