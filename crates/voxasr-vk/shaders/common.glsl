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
#endif
float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }
