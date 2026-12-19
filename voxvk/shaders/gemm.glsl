// C[m][n] (= or +=) act(sum_k A[m][k] * B[n][k] + bias[n]).
// With split-K (gl_NumWorkGroups.z > 1), workgroup z sums its share of K
// and writes the raw partial to c + z*M*N; gemm_reduce finishes.
// A is f32; B is f16 (B_F16) or f32. 64x64 output tile per workgroup,
// 256 threads, 4x4 outputs each, K in steps of 16 through shared memory.
// F32 accumulation throughout. Each thread owns rows 4*ty.. and columns
// 4*tx.., so the inner loop reads one vec4 of A and one of B from shared
// memory per 16 FMAs.
layout(local_size_x = 256) in;

layout(push_constant) uniform P {
    uvec2 a; uvec2 b; uvec2 c; uvec2 bias;
    uint M; uint N; uint K; uint flags;   // flags: 1 bias, (act << 1) 0 none 1 relu 2 silu, 8 accumulate
    uint lda; uint ldb; uint ldc; uint kchunk;
    float alpha;
} p;

shared vec4 As[16][16];
shared vec4 Bs[16][16];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint m0 = gl_WorkGroupID.y * 64u;
    uint n0 = gl_WorkGroupID.x * 64u;
    uint tx = tid & 15u;
    uint ty = tid >> 4u;
    FBuf A = FBuf(p.a);
#ifdef B_F16
    UBuf B = UBuf(p.b);
#else
    FBuf B = FBuf(p.b);
#endif
    vec4 acc[4];
    for (uint i = 0u; i < 4u; i++) acc[i] = vec4(0.0);

    uint kbeg = gl_WorkGroupID.z * p.kchunk;
    uint kend = min(p.K, kbeg + p.kchunk);
    for (uint k0 = kbeg; k0 < kend; k0 += 16u) {
        for (uint r = 0u; r < 4u; r++) {
            uint e = tid + 256u * r;
            uint row = e >> 4u;
            uint kk = e & 15u;
            uint gm = m0 + row;
            uint gk = k0 + kk;
            As[kk][row >> 2u][row & 3u] = (gm < p.M && gk < kend) ? A.v[gm * p.lda + gk] : 0.0;
        }
#ifdef B_F16
        for (uint r = 0u; r < 2u; r++) {
            uint e = tid + 256u * r;
            uint row = e >> 3u;
            uint kp = e & 7u;
            uint gn = n0 + row;
            uint gk = k0 + 2u * kp;
            vec2 f = vec2(0.0);
            if (gn < p.N && gk < kend) {
                f = unpackHalf2x16(B.v[(gn * p.ldb + gk) >> 1u]);
                if (gk + 1u >= kend) f.y = 0.0;
            }
            Bs[2u * kp][row >> 2u][row & 3u] = f.x;
            Bs[2u * kp + 1u][row >> 2u][row & 3u] = f.y;
        }
#else
        for (uint r = 0u; r < 4u; r++) {
            uint e = tid + 256u * r;
            uint row = e >> 4u;
            uint kk = e & 15u;
            uint gn = n0 + row;
            uint gk = k0 + kk;
            Bs[kk][row >> 2u][row & 3u] = (gn < p.N && gk < kend) ? B.v[gn * p.ldb + gk] : 0.0;
        }
#endif
        barrier();
        for (uint kk = 0u; kk < 16u; kk++) {
            vec4 av = As[kk][ty];
            vec4 bv = Bs[kk][tx];
            acc[0] = fma(vec4(av.x), bv, acc[0]);
            acc[1] = fma(vec4(av.y), bv, acc[1]);
            acc[2] = fma(vec4(av.z), bv, acc[2]);
            acc[3] = fma(vec4(av.w), bv, acc[3]);
        }
        barrier();
    }

    FBuf C = FBuf(p.c);
    if (gl_NumWorkGroups.z > 1u) {
        uint base = gl_WorkGroupID.z * p.M * p.N;
        for (uint i = 0u; i < 4u; i++) {
            uint gm = m0 + 4u * ty + i;
            if (gm >= p.M) continue;
            for (uint j = 0u; j < 4u; j++) {
                uint gn = n0 + 4u * tx + j;
                if (gn < p.N) C.v[base + gm * p.N + gn] = acc[i][j];
            }
        }
        return;
    }
    FBuf Bias = FBuf(p.bias);
    uint act = (p.flags >> 1u) & 3u;
    for (uint i = 0u; i < 4u; i++) {
        uint gm = m0 + 4u * ty + i;
        if (gm >= p.M) continue;
        for (uint j = 0u; j < 4u; j++) {
            uint gn = n0 + 4u * tx + j;
            if (gn >= p.N) continue;
            float v = acc[i][j];
            if ((p.flags & 1u) != 0u) v += Bias.v[gn];
            if (act == 1u) v = max(v, 0.0);
            else if (act == 2u) v = silu(v);
            uint at = gm * p.ldc + gn;
            if ((p.flags & 8u) != 0u) C.v[at] += p.alpha * v;
            else C.v[at] = v;
        }
    }
}
