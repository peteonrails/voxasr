// One activation row times quantized weights (B_Q8, B_Q4K or B_Q6K):
// y[n] (= or +=) act(sum_k x[k] * B[n][k] + bias[n]), with the activation
// row quantized first, in the workgroup, exactly as quant_q8 (QA = 1,
// blocks of 32) or quant_q8k (QA = 2, blocks of 256) would, so one dispatch
// replaces the quantize pass, the GEMM and its split-K reduce. Every thread
// quantizes 4 values per 1024 (clustered max over a 32-block's 8 threads;
// for 256-blocks, a short shared reduction), then 8 outputs of 32 lanes
// stream the weights, 16 per lane per step (two load_qb). Same push
// constants as gemm.glsl (M must be 1, no split). K a multiple of 1024 for
// QA = 2 (of 256 otherwise... see vk.rs), at most 4096.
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
shared float ra[32];
shared uint ri[32];
#endif
void main() {
    uint tid = gl_LocalInvocationID.x;
    F4Buf X = F4Buf(p.a);
    uint k4 = p.K / 4u;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 v = X.v[i];
#if QA == 1
        vec4 a = abs(v);
        float amax = subgroupClusteredMax(max(max(a.x, a.y), max(a.z, a.w)), 8u);
        float id = amax != 0.0 ? 127.0 / amax : 0.0;
        float dh = unpackHalf2x16(packHalf2x16(vec2(amax / 127.0, 0.0))).x;
        v = clamp(roundEven(v * id), -127.0, 127.0) * dh;
#endif
        xs[i] = v;
    }
    barrier();
#if QA == 2
    // Per block of 256 (64 vec4): the first value of largest magnitude, as
    // the smallest index whose magnitude is the block's maximum.
    for (uint base = 0u; base < k4; base += 256u) {
        uint i = base + tid;
        float am = 0.0;
        uint ai = 0xffffffffu;
        if (i < k4) {
            vec4 a = abs(xs[i]);
            for (uint e = 0u; e < 4u; e++) {
                if (a[e] > am) {
                    am = a[e];
                    ai = 4u * i + e;
                }
            }
        }
        // 8 threads per group: reduce in the subgroup cluster, then across
        // the 8 groups of each block in shared memory.
        float cm = subgroupClusteredMax(am, 8u);
        uint ci = subgroupClusteredMin(am == cm ? ai : 0xffffffffu, 8u);
        if ((tid & 7u) == 0u) {
            ra[tid >> 3u] = cm;
            ri[tid >> 3u] = ci;
        }
        barrier();
        if (i < k4 && (tid & 63u) == 0u) {
            uint g0 = tid >> 3u;
            float bm = ra[g0];
            uint bi = ri[g0];
            for (uint gq = 1u; gq < 8u; gq++) {
                float o = ra[g0 + gq];
                uint oi = ri[g0 + gq];
                if (o > bm || (o == bm && oi < bi)) {
                    bm = o;
                    bi = oi;
                }
            }
            ra[g0] = bm;
            ri[g0] = bi;
        }
        barrier();
        if (i < k4) {
            uint g0 = (tid >> 6u) << 3u;
            float amax = ra[g0];
            float mx = amax != 0.0 ? xs[ri[g0] >> 2u][ri[g0] & 3u] : 0.0;
            float iscale = amax != 0.0 ? -127.0 / mx : 0.0;
            float d = amax != 0.0 ? 1.0 / iscale : 0.0;
            xs[i] = min(roundEven(iscale * xs[i]), vec4(127.0)) * d;
        }
        barrier();
    }
#endif
    uint n = gl_WorkGroupID.x * 8u + (tid >> 5u);
    uint lane = tid & 31u;
    float acc = 0.0;
    if (n < p.N) {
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
