// GEMM for few rows (M <= MB): C[m][n] (= or +=) act(sum_k A[m][k] * B[n][k] + bias[n]),
// B f16 (or quantized: B_Q8, B_Q4K, B_Q6K). Bandwidth-bound regime: each weight is read once, 16 bytes per
// lane. A workgroup takes 16 output columns; 16 lanes split each column's
// K, every lane keeps MB accumulators, and A is staged 128 columns at a
// time in shared memory. K splits across gl_WorkGroupID.z like gemm.glsl
// (raw partials, finished by gemm_reduce). Same push constants as gemm.glsl.
// Needs K, lda, ldb multiples of 8 and kchunk a multiple of 128.
layout(local_size_x = 256) in;

layout(buffer_reference, std430, buffer_reference_align = 16) buffer F4Buf { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U4Buf { uvec4 v[]; };

layout(push_constant) uniform P {
    uvec2 a; uvec2 b; uvec2 c; uvec2 bias;
    uint M; uint N; uint K; uint flags;
    uint lda; uint ldb; uint ldc; uint kchunk;
    float alpha;
    uvec2 bscale;   // Q8_0: the scales (B then holds the int8 values)
} p;

// Each group of 16 lanes owns 4 output columns (64 per workgroup), so one
// read of A feeds four columns' weights.
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint lane = tid & 15u;
    uint n0 = gl_WorkGroupID.x * 64u + 4u * (tid >> 4u);
    uint kbeg = gl_WorkGroupID.z * p.kchunk;
    uint kend = min(p.K, kbeg + p.kchunk);
    F4Buf A = F4Buf(p.a);
    U4Buf B = U4Buf(p.b);
    float acc[MB][4];
    [[unroll]] for (uint m = 0u; m < MB; m++) {
        [[unroll]] for (uint r = 0u; r < 4u; r++) acc[m][r] = 0.0;
    }
    // Rows are K apart, so if every column group walked K in the same
    // order, the concurrent reads would land on few memory channels; each
    // group starts at a different step instead.
    uint steps = (kend - kbeg + 127u) / 128u;
    uint rot = (gl_WorkGroupID.x * 16u + (tid >> 4u)) % steps;
    for (uint s = 0u; s < steps; s++) {
        uint step = s + rot;
        if (step >= steps) step -= steps;
        uint k = kbeg + 128u * step + 8u * lane;
        if (k >= kend) continue;
        vec4 w0[4];
        vec4 w1[4];
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
#ifdef B_QUANT
            w0[r] = vec4(0.0);
            w1[r] = vec4(0.0);
            if (n0 + r < p.N) load_qb(p.b, p.bscale, (n0 + r) * p.ldb + k, w0[r], w1[r]);
#else
            uvec4 w = uvec4(0u);
            if (n0 + r < p.N) w = B.v[((n0 + r) * p.ldb + k) >> 3u];
            w0[r] = vec4(unpackHalf2x16(w.x), unpackHalf2x16(w.y));
            w1[r] = vec4(unpackHalf2x16(w.z), unpackHalf2x16(w.w));
#endif
        }
        [[unroll]] for (uint m = 0u; m < MB; m++) {
            if (m < p.M) {
                uint at = (m * p.lda + k) >> 2u;
                vec4 x0 = A.v[at];
                vec4 x1 = A.v[at + 1u];
                [[unroll]] for (uint r = 0u; r < 4u; r++) acc[m][r] += dot(w0[r], x0) + dot(w1[r], x1);
            }
        }
    }
    FBuf C = FBuf(p.c);
    bool split = gl_NumWorkGroups.z > 1u;
    uint act = (p.flags >> 1u) & 3u;
    [[unroll]] for (uint m = 0u; m < MB; m++) {
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            float v = subgroupClusteredAdd(acc[m][r], 16u);
            uint n = n0 + r;
            if (m >= p.M || lane != 0u || n >= p.N) continue;
            if (split) {
                C.v[gl_WorkGroupID.z * p.M * p.N + m * p.N + n] = v;
                continue;
            }
            if ((p.flags & 1u) != 0u) v += FBuf(p.bias).v[n];
            if (act == 1u) v = max(v, 0.0);
            else if (act == 2u) v = silu(v);
            else if (act == 3u) v = sigm(v);
            uint at = m * p.ldc + n;
            if ((p.flags & 8u) != 0u) C.v[at] += p.alpha * v;
            else C.v[at] = v;
        }
    }
}
