// Body of attention_flash.comp (DK = 128), attention_flash64.comp (DK =
// 64) and attention_flash160.comp (DK = 160; 6 rows, 240 of the 256
// threads own an output vec4). Relative-position attention for long sequences: a workgroup
// takes QR = 8 * 128 / DK query rows of one head and walks the keys 32 at a
// time with an online softmax (running max and sum), so its memory doesn't
// grow with T and each K row it reads serves all QR queries. Online softmax
// runs once per (query, key) across 16-lane clusters rather than once per
// feature, keeping shared memory under 10 KB for high occupancy.
// score(i, j) = ((q_i + u_h) . k_j + (q_i + v_h) . p_{T-1-i+j}) / sqrt(dk),
// over keys with |i - j| <= window (all keys when window is 0): the walk
// covers only the 32-key blocks that touch the QR rows' windows.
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
shared float sm_m[QR];
shared float sm_l[QR];
shared float sm_corr[QR];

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
        uint c = tid - q * C4;
        uint i = i0 + q;
        vec4 x = i < p.t ? QKV.v[i * stride4 + h4 + c] : vec4(0.0);
        qu4[q][c] = x + F4Buf(p.u).v[h4 + c];
        qv4[q][c] = x + F4Buf(p.vb).v[h4 + c];
    }
    if (tid < QR) {
        sm_m[tid] = -1e30;
        sm_l[tid] = 0.0;
        sm_corr[tid] = 1.0;
    }
    barrier();
    float scale = inversesqrt(float(DK));
    uint g = tid >> 3u;
    uint lane = tid & 7u;
    uint oq = tid / C4;
    uint oc = tid - oq * C4;
    uint l16 = tid & 15u;
    uint q_sm = tid >> 4u;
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
        if (q_sm < QR) {
            float s0 = sc[q_sm][l16];
            float s1 = sc[q_sm][l16 + 16u];
            float bm = subgroupClusteredMax(max(s0, s1), 16u);
            float m_old = sm_m[q_sm];
            float mn = max(m_old, bm);
            float e0 = s0 > -1e29 ? exp(s0 - mn) : 0.0;
            float e1 = s1 > -1e29 ? exp(s1 - mn) : 0.0;
            sc[q_sm][l16] = e0;
            sc[q_sm][l16 + 16u] = e1;
            float lsum = subgroupClusteredAdd(e0 + e1, 16u);
            if (l16 == 0u) {
                float corr = exp(m_old - mn);
                sm_corr[q_sm] = corr;
                sm_l[q_sm] = sm_l[q_sm] * corr + lsum;
                sm_m[q_sm] = mn;
            }
        }
        barrier();
        if (tid < OWN) {
            acc *= sm_corr[oq];
            uint jend = min(32u, p.t - j0);
            uint vbase = 2u * d4 + h4 + oc;
            for (uint jj = 0u; jj < jend; jj++) {
                acc = fma(vec4(sc[oq][jj]), QKV.v[(j0 + jj) * stride4 + vbase], acc);
            }
        }
        barrier();
    }
    if (tid < OWN && i0 + oq < p.t) F4Buf(p.o).v[(i0 + oq) * d4 + h4 + oc] = acc / sm_l[oq];
}
