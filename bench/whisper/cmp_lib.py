"""Parsing of the parity output format."""


def runs(path):
    out, cur, det = {}, None, None
    for line in open(path, encoding='utf-8', errors='replace'):
        line = line.rstrip('\n')
        if line.startswith('## '):
            f = line.split()
            if f[2] == 'detect_ms':
                det = (f[1], f[5], f[7])
                continue
            if f[2] == 'run':
                cur = (f[1], int(f[3]))
                out[cur] = {'segs': [], 'ms': float(f[5]), 'text': ''}
                if det and det[0] == f[1]:
                    out[cur]['segs'].append(f'detect {det[1]} selected {det[2]}')
                det = None
        elif cur and line.startswith('seg '):
            out[cur]['segs'].append(line)
        elif cur and line.startswith('text '):
            out[cur]['text'] = line[5:]
    return out

