// One activation row times quantized weights (B_Q8, B_Q4K, B_Q5K or B_Q6K):
// y[n] (= or +=) act(sum_k x[k] * B[n][k] + bias[n]), with the activation
// row quantized first, in the workgroup, exactly as quant_q8 (QA = 1,
// blocks of 32) or quant_q8k (QA = 2, blocks of 256) would, so one dispatch
// replaces the quantize pass, the GEMM and its split-K reduce. Every thread
// quantizes 4 values per 1024 (clustered max over a 32-block's 8 threads;
// for 256-blocks, a 3-barrier shared reduction over all blocks at once),
// then 8 outputs of 32 lanes stream the weights, 16 per lane per step.
// Same push constants as gemm.glsl (M must be 1, no split). K a multiple
// of 1024 for QA = 2 (of 256 otherwise... see vk.rs), at most 4096.
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 16) buffer F4Buf { vec4 v[]; };
layout(push_constant) uniform P {
    uvec2 a; uvec2 b; uvec2 c; uvec2 bias;
    uint M; uint N; uint K; uint flags;
    uint lda; uint ldb; uint ldc; uint kchunk;
    float alpha;
    uvec2 bscale;
} p;
shared vec4 xs[1024];
shared float red[256];
#if QA == 2
// Up to 16 blocks of 256 (K <= 4096), 4 clusters of 16 threads per block.
shared float ra[64];
shared uint ri[64];
shared float b_iscale[16];
shared float b_d[16];
#endif
void main() {
    uint tid = gl_LocalInvocationID.x;
    F4Buf X = F4Buf(p.a);
    uint k4 = p.K / 4u;
#if QA == 1
    for (uint i = tid; i < k4; i += 256u) {
        vec4 v = X.v[i];
        vec4 a = abs(v);
        float amax = subgroupClusteredMax(max(max(a.x, a.y), max(a.z, a.w)), 8u);
        float id = amax != 0.0 ? 127.0 / amax : 0.0;
        float dh = unpackHalf2x16(packHalf2x16(vec2(amax / 127.0, 0.0))).x;
        xs[i] = clamp(roundEven(v * id), -127.0, 127.0) * dh;
    }
    barrier();
#elif QA == 2
    // Pass 1: load x into xs and reduce each 16-thread quarter of every
    // 256-value block (64 vec4s) using 16-wide clustered subgroup ops.
    for (uint i = tid; i < k4; i += 256u) {
        vec4 v = X.v[i];
        xs[i] = v;
        vec4 a = abs(v);
        float am = 0.0;
        uint ai = 0xffffffffu;
        for (uint e = 0u; e < 4u; e++) {
            if (a[e] > am) {
                am = a[e];
                ai = 4u * i + e;
            }
        }
        float cm = subgroupClusteredMax(am, 16u);
        uint ci = subgroupClusteredMin(am == cm ? ai : 0xffffffffu, 16u);
        if ((i & 15u) == 0u) {
            ra[i >> 4u] = cm;
            ri[i >> 4u] = ci;
        }
    }
    barrier();
    // Pass 2: one thread per 256-value block merges its 4 quarters.
    uint nblocks = k4 >> 6u;
    if (tid < nblocks) {
        uint g0 = tid << 2u;
        float bm = ra[g0];
        uint bi = ri[g0];
        for (uint gq = 1u; gq < 4u; gq++) {
            float o = ra[g0 + gq];
            uint oi = ri[g0 + gq];
            if (o > bm || (o == bm && oi < bi)) {
                bm = o;
                bi = oi;
            }
        }
        float mx = bm != 0.0 ? xs[bi >> 2u][bi & 3u] : 0.0;
        float iscale = bm != 0.0 ? -127.0 / mx : 0.0;
        b_iscale[tid] = iscale;
        b_d[tid] = bm != 0.0 ? 1.0 / iscale : 0.0;
    }
    barrier();
    // Pass 3: quantize all blocks in place.
    for (uint i = tid; i < k4; i += 256u) {
        uint b = i >> 6u;
        xs[i] = min(roundEven(b_iscale[b] * xs[i]), vec4(127.0)) * b_d[b];
    }
    barrier();
#else
    for (uint i = tid; i < k4; i += 256u) xs[i] = X.v[i];
    barrier();
#endif
    uint n = gl_WorkGroupID.x * 8u + (tid >> 5u);
    uint lane = tid & 31u;
    float acc = 0.0;
    if (n < p.N) {
#ifdef B_Q4K
        // Each group of 16 lanes covers one 256-value Q4_K super-block:
        // lane (lane & 15) == 0 loads the header (dm + 12 bytes of scales)
        // once and broadcasts it across all 16 lanes.
        UBuf B = UBuf(p.b);
        uint l16 = lane & 15u;
        uint j = l16 >> 1u;
        uint sh = 4u * (j & 1u);
        uint nib_off = 4u + 8u * (j >> 1u) + 4u * (l16 & 1u);
        for (uint k = 16u * lane; k < p.K; k += 512u) {
            uint w0 = ((n * p.ldb + k) >> 8u) * 36u;
            uint sw0 = subgroupClusteredOr(l16 == 0u ? B.v[w0] : 0u, 16u);
            uint s1  = subgroupClusteredOr(l16 == 0u ? B.v[w0 + 1u] : 0u, 16u);
            uint s2  = subgroupClusteredOr(l16 == 0u ? B.v[w0 + 2u] : 0u, 16u);
            uint s3  = subgroupClusteredOr(l16 == 0u ? B.v[w0 + 3u] : 0u, 16u);
            vec2 dm = unpackHalf2x16(sw0);
            uint sc, mn;
            if (j < 4u) {
                sc = (s1 >> (8u * j)) & 63u;
                mn = (s2 >> (8u * j)) & 63u;
            } else {
                uint k4j = j - 4u;
                uint b_hi = (s3 >> (8u * k4j)) & 255u;
                uint b_s1 = (s1 >> (8u * k4j)) & 255u;
                uint b_s2 = (s2 >> (8u * k4j)) & 255u;
                sc = (b_hi & 15u) | ((b_s1 >> 6u) << 4u);
                mn = (b_hi >> 4u) | ((b_s2 >> 6u) << 4u);
            }
            float d1 = dm.x * float(sc);
            float m1 = dm.y * float(mn);
            uint at = w0 + nib_off;
            uint q = k >> 2u;
            vec4 x0 = xs[q];
            vec4 x1 = xs[q + 1u];
            vec4 x2 = xs[q + 2u];
            vec4 x3 = xs[q + 3u];
            float qsum = dot(u4x4((B.v[at] >> sh) & 0x0f0f0f0fu), x0)
                       + dot(u4x4((B.v[at + 1u] >> sh) & 0x0f0f0f0fu), x1)
                       + dot(u4x4((B.v[at + 2u] >> sh) & 0x0f0f0f0fu), x2)
                       + dot(u4x4((B.v[at + 3u] >> sh) & 0x0f0f0f0fu), x3);
            vec4 xs4 = x0 + x1 + x2 + x3;
            float xsum = (xs4.x + xs4.y) + (xs4.z + xs4.w);
            acc = fma(qsum, d1, fma(-xsum, m1, acc));
        }
#elif defined(B_Q5K)
        // Each group of 16 lanes covers one 256-value Q5_K super-block (44 words):
        // lane (lane & 15) == 0 loads the header (dm + 12 bytes of scales) once
        // and broadcasts it across all 16 lanes.
        UBuf B = UBuf(p.b);
        uint l16 = lane & 15u;
        uint j = l16 >> 1u;
        uint sh = 4u * (j & 1u);
        uint qh_off = 4u + 4u * (l16 & 1u);
        uint qs_off = 12u + 8u * (j >> 1u) + 4u * (l16 & 1u);
        for (uint k = 16u * lane; k < p.K; k += 512u) {
            uint w0 = ((n * p.ldb + k) >> 8u) * 44u;
            uint sw0 = subgroupClusteredOr(l16 == 0u ? B.v[w0] : 0u, 16u);
            uint s1  = subgroupClusteredOr(l16 == 0u ? B.v[w0 + 1u] : 0u, 16u);
            uint s2  = subgroupClusteredOr(l16 == 0u ? B.v[w0 + 2u] : 0u, 16u);
            uint s3  = subgroupClusteredOr(l16 == 0u ? B.v[w0 + 3u] : 0u, 16u);
            vec2 dm = unpackHalf2x16(sw0);
            uint sc, mn;
            if (j < 4u) {
                sc = (s1 >> (8u * j)) & 63u;
                mn = (s2 >> (8u * j)) & 63u;
            } else {
                uint k4j = j - 4u;
                uint b_hi = (s3 >> (8u * k4j)) & 255u;
                uint b_s1 = (s1 >> (8u * k4j)) & 255u;
                uint b_s2 = (s2 >> (8u * k4j)) & 255u;
                sc = (b_hi & 15u) | ((b_s1 >> 6u) << 4u);
                mn = (b_hi >> 4u) | ((b_s2 >> 6u) << 4u);
            }
            float d1 = dm.x * float(sc);
            float m1 = dm.y * float(mn);
            uint at_qh = w0 + qh_off;
            uint at_qs = w0 + qs_off;
            uint q = k >> 2u;
            vec4 x0 = xs[q];
            vec4 x1 = xs[q + 1u];
            vec4 x2 = xs[q + 2u];
            vec4 x3 = xs[q + 3u];
            float qsum = dot(u4x4(((B.v[at_qs] >> sh) & 0x0f0f0f0fu) | (((B.v[at_qh] >> j) & 0x01010101u) << 4u)), x0)
                       + dot(u4x4(((B.v[at_qs + 1u] >> sh) & 0x0f0f0f0fu) | (((B.v[at_qh + 1u] >> j) & 0x01010101u) << 4u)), x1)
                       + dot(u4x4(((B.v[at_qs + 2u] >> sh) & 0x0f0f0f0fu) | (((B.v[at_qh + 2u] >> j) & 0x01010101u) << 4u)), x2)
                       + dot(u4x4(((B.v[at_qs + 3u] >> sh) & 0x0f0f0f0fu) | (((B.v[at_qh + 3u] >> j) & 0x01010101u) << 4u)), x3);
            vec4 xs4 = x0 + x1 + x2 + x3;
            float xsum = (xs4.x + xs4.y) + (xs4.z + xs4.w);
            acc = fma(qsum, d1, fma(-xsum, m1, acc));
        }
#else
        for (uint k = 16u * lane; k < p.K; k += 512u) {
            vec4 l0, h0, l1, h1;
#ifdef HAVE_LOAD16
            load_qb16(p.b, p.bscale, n * p.ldb + k, l0, h0, l1, h1);
#else
            load_qb(p.b, p.bscale, n * p.ldb + k, l0, h0);
            load_qb(p.b, p.bscale, n * p.ldb + k + 8u, l1, h1);
#endif
            uint q = k >> 2u;
            acc += dot(l0, xs[q]) + dot(h0, xs[q + 1u]) + dot(l1, xs[q + 2u]) + dot(h1, xs[q + 3u]);
        }
#endif
    }
    acc = subgroupClusteredAdd(acc, 8u);
    if ((tid & 7u) == 0u) red[tid >> 3u] = acc;
    barrier();
    if (lane != 0u || n >= p.N) return;
    uint r0 = tid >> 3u;
    float v = red[r0] + red[r0 + 1u] + red[r0 + 2u] + red[r0 + 3u];
    if ((p.flags & 1u) != 0u) v += FBuf(p.bias).v[n];
    uint act = (p.flags >> 1u) & 3u;
    if (act == 1u) v = max(v, 0.0);
    else if (act == 2u) v = silu(v);
    else if (act == 3u) v = sigm(v);
    FBuf C = FBuf(p.c);
    if ((p.flags & 8u) != 0u) C.v[n] += p.alpha * v;
    else C.v[n] = v;
}
