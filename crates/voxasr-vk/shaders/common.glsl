// Shared declarations. Buffers are reached by device address (uvec2 in
// push constants), so no descriptor sets are bound.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer FBuf { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer UBuf { uint v[]; };

float silu(float x) { return x / (1.0 + exp(-x)); }
float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }
