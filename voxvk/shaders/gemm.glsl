// C[m][n] (= or +=) act(sum_k A[m][k] * B[n][k] + bias[n]).
// A is f32; B is f16 (B_F16) or f32. 64x64 output tile per workgroup,
// 256 threads, 4x4 outputs each, K in steps of 16 through shared memory.
// F32 accumulation throughout.
layout(local_size_x = 256) in;

layout(push_constant) uniform P {
    uvec2 a; uvec2 b; uvec2 c; uvec2 bias;
    uint M; uint N; uint K; uint flags;   // flags: 1 bias, (act << 1) 0 none 1 relu 2 silu, 8 accumulate
    uint lda; uint ldb; uint ldc; uint pad0;
    float alpha;
} p;

shared float As[16][68];
shared float Bs[16][68];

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
    float acc[4][4];
    for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = 0.0;

    for (uint k0 = 0u; k0 < p.K; k0 += 16u) {
        for (uint r = 0u; r < 4u; r++) {
            uint e = tid + 256u * r;
            uint row = e >> 4u;
            uint kk = e & 15u;
            uint gm = m0 + row;
            uint gk = k0 + kk;
            As[kk][row] = (gm < p.M && gk < p.K) ? A.v[gm * p.lda + gk] : 0.0;
        }
#ifdef B_F16
        for (uint r = 0u; r < 2u; r++) {
            uint e = tid + 256u * r;
            uint row = e >> 3u;
            uint kp = e & 7u;
            uint gn = n0 + row;
            uint gk = k0 + 2u * kp;
            vec2 f = vec2(0.0);
            if (gn < p.N && gk < p.K) {
                f = unpackHalf2x16(B.v[(gn * p.ldb + gk) >> 1u]);
                if (gk + 1u >= p.K) f.y = 0.0;
            }
            Bs[2u * kp][row] = f.x;
            Bs[2u * kp + 1u][row] = f.y;
        }
#else
        for (uint r = 0u; r < 4u; r++) {
            uint e = tid + 256u * r;
            uint row = e >> 4u;
            uint kk = e & 15u;
            uint gn = n0 + row;
            uint gk = k0 + kk;
            Bs[kk][row] = (gn < p.N && gk < p.K) ? B.v[gn * p.ldb + gk] : 0.0;
        }
#endif
        barrier();
        for (uint kk = 0u; kk < 16u; kk++) {
            float av[4];
            float bv[4];
            for (uint i = 0u; i < 4u; i++) av[i] = As[kk][ty + 16u * i];
            for (uint j = 0u; j < 4u; j++) bv[j] = Bs[kk][tx + 16u * j];
            for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        barrier();
    }

    FBuf C = FBuf(p.c);
    FBuf Bias = FBuf(p.bias);
    uint act = (p.flags >> 1u) & 3u;
    for (uint i = 0u; i < 4u; i++) {
        uint gm = m0 + ty + 16u * i;
        if (gm >= p.M) continue;
        for (uint j = 0u; j < 4u; j++) {
            uint gn = n0 + tx + 16u * j;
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
