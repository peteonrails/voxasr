// Body of attention_flash.comp (DK = 128), attention_flash64.comp (DK =
// 64) and attention_flash160.comp (DK = 160; 6 rows, 240 of the 256
// threads own an output vec4). Relative-position attention for long sequences: a workgroup
// takes QR = 8 * 128 / DK query rows of one head and walks the keys 32 at a
// time with an online softmax (running max and sum), so its memory doesn't
// grow with T and each K and V row it reads serves all QR queries.
// score(i, j) = ((q_i + u_h) . k_j + (q_i + v_h) . p_{T-1-i+j}) / sqrt(dk),
// over keys with |i - j| <= window (all keys when window is 0): the walk
// covers only the 32-key blocks that touch the 8 rows' windows.
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 16) buffer F4Buf { vec4 v[]; };
layout(push_constant) uniform P { uvec2 qkv; uvec2 pos; uvec2 u; uvec2 vb; uvec2 o; uint t; uint heads; uint dk; uint window; uint chunk; uint lchunks; } p;

const uint QR = 1024u / DK;

// Keys query i sees: within `window` of it (all when 0), or with `chunk`
// set, NeMo's chunked_limited mask (its chunk and `lchunks` chunks before).
bool key_visible(uint i, uint j) {
    if (p.chunk != 0u) {
        uint ci = i / p.chunk;
        uint lo = ci >= p.lchunks ? (ci - p.lchunks) * p.chunk : 0u;
        return j >= lo && j < (ci + 1u) * p.chunk;
    }
    return p.window == 0u || (j + p.window >= i && j <= i + p.window);
}
const uint C4 = DK / 4u;
// Threads that own a query row's output vec4 (all 256 unless DK = 160).
const uint OWN = QR * C4;
shared vec4 qu4[QR][C4];
shared vec4 qv4[QR][C4];
shared float sc[QR][33];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint i0 = gl_WorkGroupID.x * QR;
    uint h = gl_WorkGroupID.y;
    uint d = p.heads * DK;
    uint stride4 = (3u * d) >> 2u;
    uint d4 = d >> 2u;
    uint h4 = (h * DK) >> 2u;
    F4Buf QKV = F4Buf(p.qkv);
    F4Buf POS = F4Buf(p.pos);
    if (tid < OWN) {
        uint q = tid / C4;
        uint c = tid % C4;
        uint i = i0 + q;
        vec4 x = i < p.t ? QKV.v[i * stride4 + h4 + c] : vec4(0.0);
        qu4[q][c] = x + F4Buf(p.u).v[h4 + c];
        qv4[q][c] = x + F4Buf(p.vb).v[h4 + c];
    }
    barrier();
    float scale = inversesqrt(float(DK));
    uint g = tid >> 3u;
    uint lane = tid & 7u;
    uint oq = tid / C4;
    uint oc = tid % C4;
    float m = -1e30;
    float l = 0.0;
    vec4 acc = vec4(0.0);
    uint jbeg = 0u;
    uint jstop = p.t;
    if (p.chunk != 0u) {
        uint c0 = i0 / p.chunk;
        uint c1 = min(i0 + QR, p.t) - 1u;
        jbeg = (c0 >= p.lchunks ? (c0 - p.lchunks) * p.chunk : 0u) & ~31u;
        jstop = min(p.t, (c1 / p.chunk + 1u) * p.chunk);
    } else if (p.window != 0u) {
        jbeg = i0 > p.window ? ((i0 - p.window) & ~31u) : 0u;
        jstop = min(p.t, i0 + QR + p.window);
    }
    for (uint j0 = jbeg; j0 < jstop; j0 += 32u) {
        uint j = j0 + g;
        vec4 kv[C4 / 8u];
        for (uint c = 0u; c < C4 / 8u; c++) kv[c] = j < p.t ? QKV.v[j * stride4 + d4 + h4 + lane + 8u * c] : vec4(0.0);
        for (uint q = 0u; q < QR; q++) {
            uint i = i0 + q;
            bool live = j < p.t && i < p.t && key_visible(i, j);
            float s = 0.0;
            if (live) {
                uint r = p.t - 1u - i + j;
                for (uint c = 0u; c < C4 / 8u; c++) {
                    uint idx = lane + 8u * c;
                    s += dot(qu4[q][idx], kv[c]) + dot(qv4[q][idx], POS.v[r * d4 + h4 + idx]);
                }
            }
            s = subgroupClusteredAdd(s, 8u);
            if (lane == 0u) sc[q][g] = live ? s * scale : -1e30;
        }
        barrier();
        if (tid < OWN) {
            float bm = -1e30;
            for (uint jj = 0u; jj < 32u; jj++) bm = max(bm, sc[oq][jj]);
            float mn = max(m, bm);
            float corr = exp(m - mn);
            l *= corr;
            acc *= corr;
            uint jend = min(32u, p.t - j0);
            for (uint jj = 0u; jj < jend; jj++) {
                float e = sc[oq][jj] > -1e29 ? exp(sc[oq][jj] - mn) : 0.0;
                l += e;
                acc += e * QKV.v[(j0 + jj) * stride4 + 2u * d4 + h4 + oc];
            }
            m = mn;
        }
        barrier();
    }
    if (tid < OWN && i0 + oq < p.t) F4Buf(p.o).v[(i0 + oq) * d4 + h4 + oc] = acc / l;
}
