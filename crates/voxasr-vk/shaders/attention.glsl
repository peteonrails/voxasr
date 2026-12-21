// Body of attention.comp / attention_long.comp; MAXT bounds T.
// Shared memory for the scores limits occupancy, so short clips use a
// small MAXT and long ones the large variant.
// Relative-position self-attention, one workgroup per (query row i, head h).
// score_j = ((q_i + u_h) . k_j + (q_i + v_h) . p_{T-1-i+j}) / sqrt(dk);
// out_i = softmax(score) . V over the keys key_visible gives (|i - j| <=
// window, all keys when window is 0, or a chunked_limited mask). The Transformer-XL shift is the p index; no
// shifted matrix is materialized. Scores: the 128 threads form 16 groups of
// 8; each group takes one key j at a time, its 8 lanes read interleaved
// runs of the k and p rows (32-byte segments) and a clustered subgroup sum
// finishes the dot product. The weighted sum of V has one thread per
// output dimension.
layout(local_size_x = 128) in;
layout(push_constant) uniform P { uvec2 qkv; uvec2 pos; uvec2 u; uvec2 vb; uvec2 o; uint t; uint heads; uint dk; uint window; uint chunk; uint lchunks; } p;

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

shared float sc[MAXT];
shared float qu[256];
shared float qv[256];
shared float red[128];

void main() {
    uint i = gl_WorkGroupID.x;
    uint h = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
    uint d = p.heads * p.dk;
    uint stride = 3u * d;
    FBuf QKV = FBuf(p.qkv);
    FBuf POS = FBuf(p.pos);
    FBuf U = FBuf(p.u);
    FBuf V = FBuf(p.vb);
    for (uint e = tid; e < p.dk; e += 128u) {
        float q = QKV.v[i * stride + h * p.dk + e];
        qu[e] = q + U.v[h * p.dk + e];
        qv[e] = q + V.v[h * p.dk + e];
    }
    barrier();
    float scale = inversesqrt(float(p.dk));
    uint lane = tid & 7u;
    uint group = tid >> 3u;
    uint rounds = (p.t + 15u) / 16u;
    for (uint r = 0u; r < rounds; r++) {
        uint j = r * 16u + group;
        float s = 0.0;
        bool live = j < p.t && key_visible(i, j);
        if (live) {
            uint kb = j * stride + d + h * p.dk;
            uint pb = (p.t - 1u - i + j) * d + h * p.dk;
            for (uint e = lane; e < p.dk; e += 8u) {
                s = fma(qu[e], QKV.v[kb + e], s);
                s = fma(qv[e], POS.v[pb + e], s);
            }
        }
        s = subgroupClusteredAdd(s, 8u);
        if (lane == 0u && j < p.t) sc[j] = live ? s * scale : -1e30;
    }
    barrier();
    float mx = -1e30;
    for (uint j = tid; j < p.t; j += 128u) mx = max(mx, sc[j]);
    red[tid] = mx;
    barrier();
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) red[tid] = max(red[tid], red[tid + s]);
        barrier();
    }
    mx = red[0];
    barrier();
    float total = 0.0;
    for (uint j = tid; j < p.t; j += 128u) {
        float e = sc[j] > -1e29 ? exp(sc[j] - mx) : 0.0;
        sc[j] = e;
        total += e;
    }
    red[tid] = total;
    barrier();
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) red[tid] += red[tid + s];
        barrier();
    }
    float inv = 1.0 / red[0];
    FBuf O = FBuf(p.o);
    for (uint e = tid; e < p.dk; e += 128u) {
        float acc = 0.0;
        uint vb = 2u * d + h * p.dk + e;
        for (uint j = 0u; j < p.t; j++) acc = fma(sc[j], QKV.v[j * stride + vb], acc);
        O.v[i * d + h * p.dk + e] = acc * inv;
    }
}
