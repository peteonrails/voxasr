// Large-M GEMM, B f16 (or quantized: B_Q8, B_Q4K, B_Q6K): C[m][n] (= or +=) act(sum_k A[m][k] * B[n][k] + bias[n]).
// 128 x (16*TN) output tile per workgroup, 256 threads as 16 x 16, each
// owning 8 rows (8*ty..) and TN columns (TN*tx..): per k step it reads two
// vec4 of A and TN/4 vec4 of B from shared memory for 8*TN FMAs. K goes 32
// at a time with the next slice prefetched into registers. Same push
// constants and split-K convention as gemm.glsl. K, lda, ldb multiples of 8.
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

const uint BN = 16u * TN;
shared vec4 As[32][32];
shared vec4 Bs[32][BN / 4u];

// A: thread loads row tid >> 1, k 16 * (tid & 1) .. +16 (four vec4).
// B: thread loads rows (tid >> 2) + 64 * r, k 8 * (tid & 3) .. +8, r < TN / 4.
#ifdef B_QUANT
#define BRAW vec4
#define NRAW (TN / 2u)
#else
#define BRAW uvec4
#define NRAW (TN / 4u)
#endif

void load_tile(uint m0, uint n0, uint k0, uint kend, out vec4 a[4], out BRAW b[NRAW]) {
    uint tid = gl_LocalInvocationID.x;
    uint row = tid >> 1u;
    uint gk = k0 + 16u * (tid & 1u);
    uint gm = m0 + row;
    F4Buf A = F4Buf(p.a);
    for (uint q = 0u; q < 4u; q++) {
        a[q] = (gm < p.M && gk + 4u * q < kend) ? A.v[(gm * p.lda + gk + 4u * q) >> 2u] : vec4(0.0);
    }
    uint bk = k0 + 8u * (tid & 3u);
#ifdef B_QUANT
    for (uint r = 0u; r < TN / 4u; r++) {
        uint gn = n0 + (tid >> 2u) + 64u * r;
        b[2u * r] = vec4(0.0);
        b[2u * r + 1u] = vec4(0.0);
        if (gn < p.N && bk < kend) load_qb(p.b, p.bscale, gn * p.ldb + bk, b[2u * r], b[2u * r + 1u]);
    }
#else
    U4Buf B = U4Buf(p.b);
    for (uint r = 0u; r < TN / 4u; r++) {
        uint gn = n0 + (tid >> 2u) + 64u * r;
        b[r] = (gn < p.N && bk < kend) ? B.v[(gn * p.ldb + bk) >> 3u] : uvec4(0u);
    }
#endif
}

void store_tile(vec4 a[4], BRAW b[NRAW]) {
    uint tid = gl_LocalInvocationID.x;
    uint row = tid >> 1u;
    uint kq = 16u * (tid & 1u);
    for (uint q = 0u; q < 4u; q++) {
        for (uint e = 0u; e < 4u; e++) As[kq + 4u * q + e][row >> 2u][row & 3u] = a[q][e];
    }
    uint bk = 8u * (tid & 3u);
#ifdef B_QUANT
    for (uint r = 0u; r < TN / 4u; r++) {
        uint br = (tid >> 2u) + 64u * r;
        for (uint e = 0u; e < 4u; e++) {
            Bs[bk + e][br >> 2u][br & 3u] = b[2u * r][e];
            Bs[bk + 4u + e][br >> 2u][br & 3u] = b[2u * r + 1u][e];
        }
    }
#else
    for (uint r = 0u; r < TN / 4u; r++) {
        uint br = (tid >> 2u) + 64u * r;
        vec2 h0 = unpackHalf2x16(b[r].x);
        vec2 h1 = unpackHalf2x16(b[r].y);
        vec2 h2 = unpackHalf2x16(b[r].z);
        vec2 h3 = unpackHalf2x16(b[r].w);
        Bs[bk][br >> 2u][br & 3u] = h0.x;
        Bs[bk + 1u][br >> 2u][br & 3u] = h0.y;
        Bs[bk + 2u][br >> 2u][br & 3u] = h1.x;
        Bs[bk + 3u][br >> 2u][br & 3u] = h1.y;
        Bs[bk + 4u][br >> 2u][br & 3u] = h2.x;
        Bs[bk + 5u][br >> 2u][br & 3u] = h2.y;
        Bs[bk + 6u][br >> 2u][br & 3u] = h3.x;
        Bs[bk + 7u][br >> 2u][br & 3u] = h3.y;
    }
#endif
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint m0 = gl_WorkGroupID.y * 128u;
    uint n0 = gl_WorkGroupID.x * BN;
    uint tx = tid & 15u;
    uint ty = tid >> 4u;
    vec4 acc[8][TN / 4u];
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        [[unroll]] for (uint j = 0u; j < TN / 4u; j++) acc[i][j] = vec4(0.0);
    }
    uint kbeg = gl_WorkGroupID.z * p.kchunk;
    uint kend = min(p.K, kbeg + p.kchunk);
    vec4 a[4];
    BRAW b[NRAW];
    load_tile(m0, n0, kbeg, kend, a, b);
    for (uint k0 = kbeg; k0 < kend; k0 += 32u) {
        barrier();
        store_tile(a, b);
        barrier();
        if (k0 + 32u < kend) load_tile(m0, n0, k0 + 32u, kend, a, b);
        [[unroll]] for (uint kk = 0u; kk < 32u; kk++) {
            vec4 a0 = As[kk][2u * ty];
            vec4 a1 = As[kk][2u * ty + 1u];
            vec4 bv[TN / 4u];
            [[unroll]] for (uint j = 0u; j < TN / 4u; j++) bv[j] = Bs[kk][(TN / 4u) * tx + j];
            [[unroll]] for (uint j = 0u; j < TN / 4u; j++) {
                acc[0][j] = fma(vec4(a0.x), bv[j], acc[0][j]);
                acc[1][j] = fma(vec4(a0.y), bv[j], acc[1][j]);
                acc[2][j] = fma(vec4(a0.z), bv[j], acc[2][j]);
                acc[3][j] = fma(vec4(a0.w), bv[j], acc[3][j]);
                acc[4][j] = fma(vec4(a1.x), bv[j], acc[4][j]);
                acc[5][j] = fma(vec4(a1.y), bv[j], acc[5][j]);
                acc[6][j] = fma(vec4(a1.z), bv[j], acc[6][j]);
                acc[7][j] = fma(vec4(a1.w), bv[j], acc[7][j]);
            }
        }
    }
    FBuf C = FBuf(p.c);
    bool split = gl_NumWorkGroups.z > 1u;
    uint act = (p.flags >> 1u) & 3u;
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        uint gm = m0 + 8u * ty + i;
        if (gm >= p.M) continue;
        [[unroll]] for (uint j = 0u; j < TN / 4u; j++) {
            [[unroll]] for (uint e = 0u; e < 4u; e++) {
                uint gn = n0 + TN * tx + 4u * j + e;
                if (gn >= p.N) continue;
                float v = acc[i][j][e];
                if (split) {
                    C.v[gl_WorkGroupID.z * p.M * p.N + gm * p.N + gn] = v;
                    continue;
                }
                if ((p.flags & 1u) != 0u) v += FBuf(p.bias).v[gn];
                if (act == 1u) v = max(v, 0.0);
                else if (act == 2u) v = silu(v);
                else if (act == 3u) v = sigm(v);
                uint at = gm * p.ldc + gn;
                if ((p.flags & 8u) != 0u) C.v[at] += p.alpha * v;
                else C.v[at] = v;
            }
        }
    }
}
