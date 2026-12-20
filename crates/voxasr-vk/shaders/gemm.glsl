// C[m][n] (= or +=) act(sum_k A[m][k] * B[n][k] + bias[n]).
// A is f32; B is f16 (B_F16), quantized (B_Q8, B_Q4K, B_Q6K: see common.glsl) or f32. 64x64 output tile per workgroup,
// 256 threads, each owning a 4x4 block (rows 4*ty.., columns 4*tx..).
// K advances 32 at a time through shared memory; the next slice of A and
// B is loaded into registers while the current one is multiplied. F32
// accumulation throughout.
// With split-K (gl_NumWorkGroups.z > 1), workgroup z sums its share of K
// and writes the raw partial to c + z*M*N; gemm_reduce finishes.
// Requires K, lda and ldb to be multiples of 8 (checked on the host).
layout(local_size_x = 256) in;

layout(buffer_reference, std430, buffer_reference_align = 16) buffer F4Buf { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U4Buf { uvec4 v[]; };

layout(push_constant) uniform P {
    uvec2 a; uvec2 b; uvec2 c; uvec2 bias;
    uint M; uint N; uint K; uint flags;   // flags: 1 bias, (act << 1) 0 none 1 relu 2 silu 3 sigmoid, 8 accumulate
    uint lda; uint ldb; uint ldc; uint kchunk;
    float alpha;
    uvec2 bscale;   // Q8_0: the scales (B then holds the int8 values)
} p;

shared vec4 As[32][16];
shared vec4 Bs[32][16];

// Thread tid loads row (tid >> 2) of the A and B tiles, k offset 8 * (tid & 3).
void load_tile(uint m0, uint n0, uint k0, uint kend, out vec4 a0, out vec4 a1, out vec4 b0, out vec4 b1) {
    uint tid = gl_LocalInvocationID.x;
    uint row = tid >> 2u;
    uint kq = (tid & 3u) * 8u;
    uint gk = k0 + kq;
    uint gm = m0 + row;
    a0 = vec4(0.0);
    a1 = vec4(0.0);
    if (gm < p.M && gk < kend) {
        F4Buf A = F4Buf(p.a);
        uint at = (gm * p.lda + gk) >> 2u;
        a0 = A.v[at];
        a1 = A.v[at + 1u];
    }
    uint gn = n0 + row;
    b0 = vec4(0.0);
    b1 = vec4(0.0);
    if (gn < p.N && gk < kend) {
#if defined(B_QUANT)
        load_qb(p.b, p.bscale, gn * p.ldb + gk, b0, b1);
#elif defined(B_F16)
        U4Buf B = U4Buf(p.b);
        uvec4 w = B.v[(gn * p.ldb + gk) >> 3u];
        b0 = vec4(unpackHalf2x16(w.x), unpackHalf2x16(w.y));
        b1 = vec4(unpackHalf2x16(w.z), unpackHalf2x16(w.w));
#else
        F4Buf B = F4Buf(p.b);
        uint at = (gn * p.ldb + gk) >> 2u;
        b0 = B.v[at];
        b1 = B.v[at + 1u];
#endif
    }
}

void store_tile(vec4 a0, vec4 a1, vec4 b0, vec4 b1) {
    uint tid = gl_LocalInvocationID.x;
    uint row = tid >> 2u;
    uint kq = (tid & 3u) * 8u;
    uint r4 = row >> 2u;
    uint rc = row & 3u;
    for (uint q = 0u; q < 4u; q++) {
        As[kq + q][r4][rc] = a0[q];
        As[kq + 4u + q][r4][rc] = a1[q];
        Bs[kq + q][r4][rc] = b0[q];
        Bs[kq + 4u + q][r4][rc] = b1[q];
    }
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint m0 = gl_WorkGroupID.y * 64u;
    uint n0 = gl_WorkGroupID.x * 64u;
    uint tx = tid & 15u;
    uint ty = tid >> 4u;
    vec4 acc[4];
    for (uint i = 0u; i < 4u; i++) acc[i] = vec4(0.0);

    uint kbeg = gl_WorkGroupID.z * p.kchunk;
    uint kend = min(p.K, kbeg + p.kchunk);
    vec4 a0, a1, b0, b1;
    load_tile(m0, n0, kbeg, kend, a0, a1, b0, b1);
    for (uint k0 = kbeg; k0 < kend; k0 += 32u) {
        barrier();
        store_tile(a0, a1, b0, b1);
        barrier();
        if (k0 + 32u < kend) load_tile(m0, n0, k0 + 32u, kend, a0, a1, b0, b1);
        for (uint kk = 0u; kk < 32u; kk++) {
            vec4 av = As[kk][ty];
            vec4 bv = Bs[kk][tx];
            acc[0] = fma(vec4(av.x), bv, acc[0]);
            acc[1] = fma(vec4(av.y), bv, acc[1]);
            acc[2] = fma(vec4(av.z), bv, acc[2]);
            acc[3] = fma(vec4(av.w), bv, acc[3]);
        }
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
            else if (act == 3u) v = sigm(v);
            uint at = gm * p.ldc + gn;
            if ((p.flags & 8u) != 0u) C.v[at] += p.alpha * v;
            else C.v[at] = v;
        }
    }
}
