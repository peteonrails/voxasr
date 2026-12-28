// Shared declarations. Buffers are reached by device address (uvec2 in
// push constants), so no descriptor sets are bound.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer FBuf { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer UBuf { uint v[]; };

float silu(float x) { return x / (1.0 + exp(-x)); }

#ifdef B_Q8
// Q8_0 weights as voxasr repacks them: int8 values [N][ldb] at one address,
// one f16 scale per 32 values at another. Dequantized values are exact in f32.
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U2Buf { uvec2 v[]; };
vec4 i8x4(uint w) {
    int s = int(w);
    return vec4(float(bitfieldExtract(s, 0, 8)), float(bitfieldExtract(s, 8, 8)), float(bitfieldExtract(s, 16, 8)), float(bitfieldExtract(s, 24, 8)));
}
float q8_scale(uvec2 scales, uint idx) {
    uint si = idx >> 5u;
    vec2 two = unpackHalf2x16(UBuf(scales).v[si >> 1u]);
    return (si & 1u) == 0u ? two.x : two.y;
}
// Weights idx..idx+7 (idx = n * ldb + k, k a multiple of 8).
void load_q8(uvec2 q, uvec2 scales, uint idx, out vec4 lo, out vec4 hi) {
    uvec2 w = U2Buf(q).v[idx >> 3u];
    float d = q8_scale(scales, idx);
    lo = i8x4(w.x) * d;
    hi = i8x4(w.y) * d;
}
#define B_QUANT 1
void load_qb(uvec2 q, uvec2 scales, uint idx, out vec4 lo, out vec4 hi) { load_q8(q, scales, idx, lo, hi); }
#endif

#ifdef B_Q4K
// Q4_K weights as the file holds them (ggml's block_q4_K): per row, super-
// blocks of 256 values in 144 bytes (36 words): f16 d and dmin, 12 bytes of
// 6-bit scales and mins for 8 sub-blocks of 32, 128 bytes of nibbles. Value
// e of a super-block is d * sc - dmin * m of sub-block e / 32, its 4-bit q
// the low (even sub-block) or high (odd) nibble of byte 32 (e / 64) + e % 32.
uint q4k_byte(UBuf B, uint w0, uint i) { return (B.v[w0 + (i >> 2u)] >> (8u * (i & 3u))) & 0xffu; }
vec4 u4x4(uint w) { return vec4(float(w & 0xffu), float((w >> 8u) & 0xffu), float((w >> 16u) & 0xffu), float(w >> 24u)); }
// Weights idx..idx+7 (idx = n * ldb + k, k a multiple of 8, ldb of 256).
void load_qb(uvec2 b, uvec2 unused, uint idx, out vec4 lo, out vec4 hi) {
    UBuf B = UBuf(b);
    uint w0 = (idx >> 8u) * 36u;
    uint e = idx & 255u;
    uint j = e >> 5u;
    vec2 dm = unpackHalf2x16(B.v[w0]);
    uint sc, m;
    if (j < 4u) {
        sc = q4k_byte(B, w0 + 1u, j) & 63u;
        m = q4k_byte(B, w0 + 1u, j + 4u) & 63u;
    } else {
        sc = (q4k_byte(B, w0 + 1u, j + 4u) & 15u) | ((q4k_byte(B, w0 + 1u, j - 4u) >> 6u) << 4u);
        m = (q4k_byte(B, w0 + 1u, j + 4u) >> 4u) | ((q4k_byte(B, w0 + 1u, j) >> 6u) << 4u);
    }
    float d1 = dm.x * float(sc);
    float m1 = dm.y * float(m);
    uint at = w0 + 4u + ((32u * (j >> 1u) + (e & 31u)) >> 2u);
    uint sh = 4u * (j & 1u);
    uint q0 = (B.v[at] >> sh) & 0x0f0f0f0fu;
    uint q1 = (B.v[at + 1u] >> sh) & 0x0f0f0f0fu;
    lo = u4x4(q0) * d1 - m1;
    hi = u4x4(q1) * d1 - m1;
}
// Weights idx..idx+15 (idx a multiple of 16: one sub-block, one decode).
#define HAVE_LOAD16 1
void load_qb16(uvec2 b, uvec2 unused, uint idx, out vec4 x0, out vec4 x1, out vec4 x2, out vec4 x3) {
    UBuf B = UBuf(b);
    uint w0 = (idx >> 8u) * 36u;
    uint e = idx & 255u;
    uint j = e >> 5u;
    vec2 dm = unpackHalf2x16(B.v[w0]);
    uint sc, m;
    if (j < 4u) {
        sc = q4k_byte(B, w0 + 1u, j) & 63u;
        m = q4k_byte(B, w0 + 1u, j + 4u) & 63u;
    } else {
        sc = (q4k_byte(B, w0 + 1u, j + 4u) & 15u) | ((q4k_byte(B, w0 + 1u, j - 4u) >> 6u) << 4u);
        m = (q4k_byte(B, w0 + 1u, j + 4u) >> 4u) | ((q4k_byte(B, w0 + 1u, j) >> 6u) << 4u);
    }
    float d1 = dm.x * float(sc);
    float m1 = dm.y * float(m);
    uint at = w0 + 4u + ((32u * (j >> 1u) + (e & 31u)) >> 2u);
    uint sh = 4u * (j & 1u);
    x0 = u4x4((B.v[at] >> sh) & 0x0f0f0f0fu) * d1 - m1;
    x1 = u4x4((B.v[at + 1u] >> sh) & 0x0f0f0f0fu) * d1 - m1;
    x2 = u4x4((B.v[at + 2u] >> sh) & 0x0f0f0f0fu) * d1 - m1;
    x3 = u4x4((B.v[at + 3u] >> sh) & 0x0f0f0f0fu) * d1 - m1;
}
#define B_QUANT 1
#endif

#ifdef B_Q5K
// Q5_K weights as the file holds them (ggml's block_q5_K): per row, super-
// blocks of 256 values in 176 bytes (44 words): f16 d and dmin (word 0),
// 12 bytes of 6-bit scales and mins for 8 sub-blocks of 32 (words 1..3),
// 32 bytes of high bits qh (words 4..11), 128 bytes of low nibbles qs
// (words 12..43). Value 32j + l has 5-bit q = lo4 | (((qh[l] >> j) & 1) << 4).
uint q5k_byte(UBuf B, uint w0, uint i) { return (B.v[w0 + (i >> 2u)] >> (8u * (i & 3u))) & 0xffu; }
vec4 u4x4(uint w) { return vec4(float(w & 0xffu), float((w >> 8u) & 0xffu), float((w >> 16u) & 0xffu), float(w >> 24u)); }
// Weights idx..idx+7 (idx = n * ldb + k, k a multiple of 8, ldb of 256).
void load_qb(uvec2 b, uvec2 unused, uint idx, out vec4 lo, out vec4 hi) {
    UBuf B = UBuf(b);
    uint w0 = (idx >> 8u) * 44u;
    uint e = idx & 255u;
    uint j = e >> 5u;
    uint l = e & 31u;
    vec2 dm = unpackHalf2x16(B.v[w0]);
    uint sc, m;
    if (j < 4u) {
        sc = q5k_byte(B, w0 + 1u, j) & 63u;
        m = q5k_byte(B, w0 + 1u, j + 4u) & 63u;
    } else {
        sc = (q5k_byte(B, w0 + 1u, j + 4u) & 15u) | ((q5k_byte(B, w0 + 1u, j - 4u) >> 6u) << 4u);
        m = (q5k_byte(B, w0 + 1u, j + 4u) >> 4u) | ((q5k_byte(B, w0 + 1u, j) >> 6u) << 4u);
    }
    float d1 = dm.x * float(sc);
    float m1 = dm.y * float(m);
    uint at_qh = w0 + 4u + (l >> 2u);
    uint at_qs = w0 + 12u + ((32u * (j >> 1u) + l) >> 2u);
    uint sh = 4u * (j & 1u);
    uint q0 = ((B.v[at_qs] >> sh) & 0x0f0f0f0fu) | (((B.v[at_qh] >> j) & 0x01010101u) << 4u);
    uint q1 = ((B.v[at_qs + 1u] >> sh) & 0x0f0f0f0fu) | (((B.v[at_qh + 1u] >> j) & 0x01010101u) << 4u);
    lo = u4x4(q0) * d1 - m1;
    hi = u4x4(q1) * d1 - m1;
}
// Weights idx..idx+15 (idx a multiple of 16: one sub-block, one decode).
#define HAVE_LOAD16 1
void load_qb16(uvec2 b, uvec2 unused, uint idx, out vec4 x0, out vec4 x1, out vec4 x2, out vec4 x3) {
    UBuf B = UBuf(b);
    uint w0 = (idx >> 8u) * 44u;
    uint e = idx & 255u;
    uint j = e >> 5u;
    uint l = e & 31u;
    vec2 dm = unpackHalf2x16(B.v[w0]);
    uint sc, m;
    if (j < 4u) {
        sc = q5k_byte(B, w0 + 1u, j) & 63u;
        m = q5k_byte(B, w0 + 1u, j + 4u) & 63u;
    } else {
        sc = (q5k_byte(B, w0 + 1u, j + 4u) & 15u) | ((q5k_byte(B, w0 + 1u, j - 4u) >> 6u) << 4u);
        m = (q5k_byte(B, w0 + 1u, j + 4u) >> 4u) | ((q5k_byte(B, w0 + 1u, j) >> 6u) << 4u);
    }
    float d1 = dm.x * float(sc);
    float m1 = dm.y * float(m);
    uint at_qh = w0 + 4u + (l >> 2u);
    uint at_qs = w0 + 12u + ((32u * (j >> 1u) + l) >> 2u);
    uint sh = 4u * (j & 1u);
    x0 = u4x4(((B.v[at_qs] >> sh) & 0x0f0f0f0fu) | (((B.v[at_qh] >> j) & 0x01010101u) << 4u)) * d1 - m1;
    x1 = u4x4(((B.v[at_qs + 1u] >> sh) & 0x0f0f0f0fu) | (((B.v[at_qh + 1u] >> j) & 0x01010101u) << 4u)) * d1 - m1;
    x2 = u4x4(((B.v[at_qs + 2u] >> sh) & 0x0f0f0f0fu) | (((B.v[at_qh + 2u] >> j) & 0x01010101u) << 4u)) * d1 - m1;
    x3 = u4x4(((B.v[at_qs + 3u] >> sh) & 0x0f0f0f0fu) | (((B.v[at_qh + 3u] >> j) & 0x01010101u) << 4u)) * d1 - m1;
}
#define B_QUANT 1
#endif

#ifdef B_Q6K
// Q6_K weights as voxasr repacks them: int8 values q - 32 [N][ldb] at one
// address, one f32 scale d * sc per 16 values at another (exact in f32).
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U2Buf { uvec2 v[]; };
vec4 i8x4(uint w) {
    int s = int(w);
    return vec4(float(bitfieldExtract(s, 0, 8)), float(bitfieldExtract(s, 8, 8)), float(bitfieldExtract(s, 16, 8)), float(bitfieldExtract(s, 24, 8)));
}
void load_qb(uvec2 q, uvec2 scales, uint idx, out vec4 lo, out vec4 hi) {
    uvec2 w = U2Buf(q).v[idx >> 3u];
    float d = FBuf(scales).v[idx >> 4u];
    lo = i8x4(w.x) * d;
    hi = i8x4(w.y) * d;
}
#define B_QUANT 1
#endif
float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }
