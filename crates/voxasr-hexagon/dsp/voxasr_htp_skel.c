/*
 * Freestanding Qualcomm Hexagon cDSP HVX 128-byte kernel skeleton library
 * for VoxASR (libvoxasr_htp_v73.so, libvoxasr_htp_v75.so, libvoxasr_htp_v79.so).
 *
 * Built with upstream LLVM Clang (--target=hexagon-unknown-none-elf) and
 * ld.lld with zero proprietary Hexagon SDK build-time dependencies.
 *
 * At runtime inside Qualcomm's unsigned FastRPC user PD (fastrpc_shell_unsigned),
 * weak QuRT HVX lock symbols resolve automatically if exported by the shell.
 */

#include <stddef.h>
#include <stdint.h>

#include "voxasr_htp_abi.h"

#if defined(__hexagon__) && defined(__HVX__)
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#define VOXASR_USE_HVX 1
#else
#define VOXASR_USE_HVX 0
#endif

/* Hexagon DSP QuRT HVX lock mode (from qurt_hvx.h). */
#define QURT_HVX_MODE_128B 1

#if defined(__hexagon__)
__attribute__((weak)) extern int qurt_hvx_lock(int mode);
__attribute__((weak)) extern int qurt_hvx_unlock(void);
__attribute__((weak)) extern unsigned int qurt_hvx_get_units(void);
#endif

/*
 * FastRPC remote_arg layout matching the target's pointer/size_t width:
 * on 32-bit ILP32 Hexagon DSP: sizeof(buf) == 8, sizeof(remote_arg) == 8.
 * On 64-bit host (for host-side ABI verification tests): sizeof(remote_arg) == 16.
 */
typedef struct {
    void *pv;
    size_t nLen;
} voxasr_remote_buf_t;

typedef struct {
    int32_t fd;
    uint32_t offset;
} voxasr_remote_dma_t;

typedef union {
    voxasr_remote_buf_t buf;
    uint32_t h;
    uint64_t h64;
    voxasr_remote_dma_t dma;
} voxasr_remote_arg_t;

/* ------------------------------------------------------------------ scalar math */

static inline float f32_from_bits(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = u;
    return v.f;
}

static inline uint32_t f32_to_bits(float f) {
    union {
        float f;
        uint32_t u;
    } v;
    v.f = f;
    return v.u;
}

static inline float f32_abs(float x) {
    return f32_from_bits(f32_to_bits(x) & 0x7fffffffu);
}

static inline int f32_is_nan(float x) {
    return x != x;
}

/* Exact IEEE-754 binary16 -> binary32 conversion (normals, subnormals, inf, NaN). */
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t man = (uint32_t)h & 0x3ffu;
    if (exp == 0u) {
        if (man == 0u) {
            return f32_from_bits(sign);
        }
        float v = (float)man * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        return f32_from_bits(sign | 0x7f800000u | (man << 13));
    }
    return f32_from_bits(sign | ((exp + 112u) << 23) | (man << 13));
}

/* Exact IEEE-754 binary32 -> binary16 round-to-nearest-even. */
static inline uint16_t f32_to_f16(float x) {
    uint32_t b = f32_to_bits(x);
    uint16_t sign = (uint16_t)((b >> 16) & 0x8000u);
    int32_t exp = (int32_t)((b >> 23) & 0xffu);
    uint32_t man = b & 0x7fffffu;
    if (exp == 255) {
        return (uint16_t)(sign | 0x7c00u | (man ? (uint16_t)(0x200u | (man >> 13)) : 0u));
    }
    int32_t e = exp - 127 + 15;
    if (e >= 31) {
        return (uint16_t)(sign | 0x7c00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        uint32_t m = man | 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half = 1u << (shift - 1u);
        uint32_t rest = m & ((1u << shift) - 1u);
        uint32_t v = m >> shift;
        if (rest > half || (rest == half && (v & 1u) != 0u)) {
            v += 1u;
        }
        return (uint16_t)(sign | (uint16_t)v);
    }
    uint32_t v = ((uint32_t)e << 10) | (man >> 13);
    uint32_t rest = man & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (v & 1u) != 0u)) {
        v += 1u;
    }
    return (uint16_t)(sign | (uint16_t)v);
}

/*
 * Freestanding reciprocal 1/x accurate to < 1 ULP over normal f32 values
 * without calling __hexagon_divsf3.
 */
static inline float fast_rcp(float x) {
    if (f32_is_nan(x)) {
        return x;
    }
    uint32_t ux = f32_to_bits(x);
    uint32_t sign = ux & 0x80000000u;
    uint32_t mag = ux & 0x7fffffffu;
    if (mag == 0u) {
        return f32_from_bits(sign | 0x7f800000u);
    }
    if (mag >= 0x7f800000u) {
        return f32_from_bits(sign);
    }
    float ax = f32_from_bits(mag);
    float post = 1.0f;
    if (mag >= 0x7c000000u) {
        /* Scale down near FLT_MAX (e.g. exp(88)) so 0x7ef311c3 - mag stays normal. */
        ax *= f32_from_bits(0x1f800000u); /* 2^-64 */
        post = f32_from_bits(0x1f800000u);
        mag = f32_to_bits(ax);
    } else if (mag < 0x04000000u) {
        ax *= f32_from_bits(0x5f800000u); /* 2^+64 */
        post = f32_from_bits(0x5f800000u);
        mag = f32_to_bits(ax);
    }
    /* Initial guess from IEEE exponent complement, then 4 Newton-Raphson steps. */
    float y = f32_from_bits(0x7ef311c3u - mag);
    y = y * (2.0f - ax * y);
    y = y * (2.0f - ax * y);
    y = y * (2.0f - ax * y);
    y = y * (2.0f - ax * y);
    y *= post;
    return f32_from_bits(f32_to_bits(y) | sign);
}

/* Freestanding 1/sqrt(x) accurate to < 1 ULP without calling libm sqrtf. */
static inline float fast_rsqrt(float x) {
    if (f32_is_nan(x) || x <= 0.0f) {
        return 0.0f;
    }
    uint32_t ux = f32_to_bits(x);
    float y = f32_from_bits(0x5f375a86u - (ux >> 1));
    float half_x = 0.5f * x;
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

/* Matches voxasr_core::kernels::exp exactly (degree-6 polynomial on [-87, 88]). */
static inline float fast_exp(float x) {
    if (f32_is_nan(x)) {
        return x;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    if (x < -87.0f) {
        x = -87.0f;
    }
    float t = x * 1.442695f + 12582912.0f;
    float n = t - 12582912.0f;
    float r = (x - n * 0.69314575f) - n * 1.4286068e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    uint32_t bits = (uint32_t)((int32_t)n + 127);
    return p * f32_from_bits(bits << 23);
}

static inline float fast_sigmoid(float x) {
    return fast_rcp(1.0f + fast_exp(-x));
}

static inline float fast_silu(float x) {
    return x * fast_rcp(1.0f + fast_exp(-x));
}

static inline float fast_gelu(float x) {
    float t = (((x * x) * 0.044715f + 1.0f) * x) * 1.5957691f;
    return x * fast_rcp(1.0f + fast_exp(0.0f - t));
}

static inline float apply_act(float v, uint32_t act) {
    switch (act) {
        case VOXASR_HTP_ACT_RELU:
            return v > 0.0f ? v : 0.0f;
        case VOXASR_HTP_ACT_SILU:
            return fast_silu(v);
        case VOXASR_HTP_ACT_SIGMOID:
            return fast_sigmoid(v);
        case VOXASR_HTP_ACT_GELU:
            return fast_gelu(v);
        default:
            return v;
    }
}

/* Round finite |x| <= 1e6 to nearest integer, ties to even (no libm rintf). */
static inline int32_t round_ties_even_i32(float x) {
    if (f32_is_nan(x)) {
        return 0;
    }
    if (x >= 127.0f) {
        return 127;
    }
    if (x <= -128.0f) {
        return -128;
    }
    float bias = x >= 0.0f ? 12582912.0f : -12582912.0f;
    float r = (x + bias) - bias;
    return (int32_t)r;
}

/* ------------------------------------------------------------------ HVX helpers */

#if VOXASR_USE_HVX

static inline HVX_Vector hvx_splat_f32(float v) {
    return Q6_V_vsplat_R((int32_t)f32_to_bits(v));
}

static inline HVX_Vector hvx_add_f32(HVX_Vector a, HVX_Vector b) {
#if defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79
    return Q6_Vsf_vadd_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
#endif
}

static inline HVX_Vector hvx_sub_f32(HVX_Vector a, HVX_Vector b) {
#if defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79
    return Q6_Vsf_vsub_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
#endif
}

static inline HVX_Vector hvx_mul_f32(HVX_Vector a, HVX_Vector b) {
#if defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79
    return Q6_Vsf_vmpy_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
#endif
}

static inline HVX_Vector hvx_fma_qf32(HVX_Vector acc_qf32, HVX_Vector a_sf, HVX_Vector b_sf) {
    HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(a_sf, b_sf);
    return Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf32, prod);
}

static inline float hvx_reduce_sum_f32(HVX_Vector v_sf) {
    float buf[32] __attribute__((aligned(128)));
    *(HVX_Vector *)buf = v_sf;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = 0; i < 32; i += 4) {
        s0 += buf[i + 0];
        s1 += buf[i + 1];
        s2 += buf[i + 2];
        s3 += buf[i + 3];
    }
    return (s0 + s1) + (s2 + s3);
}

/* Convert 64 IEEE binary16 values in `vh` to two ordered f32 vectors (lo = 0..31, hi = 32..63). */
static inline HVX_VectorPair hvx_f16_to_f32_pair(HVX_Vector vh) {
    HVX_Vector one_hf = Q6_Vh_vsplat_R(0x3c00); /* 1.0 in IEEE binary16 */
#if defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79
    HVX_VectorPair p = Q6_Wsf_vmpy_VhfVhf(vh, one_hf);
    return Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4);
#else
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(vh, one_hf);
    HVX_Vector lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
    HVX_Vector hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));
    return Q6_W_vshuff_VVR(hi, lo, -4);
#endif
}

/* Dot product of two f32 vectors of length k using HVX 32-lane QF32/SF32 FMA. */
static inline float hvx_dot_f32(const float *a, const float *b, uint32_t k) {
    uint32_t i = 0u;
    float sum = 0.0f;
    if (k >= 32u) {
        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        for (; i + 64u <= k; i += 64u) {
            HVX_Vector va0 = *(const HVX_UVector *)(a + i);
            HVX_Vector vb0 = *(const HVX_UVector *)(b + i);
            HVX_Vector va1 = *(const HVX_UVector *)(a + i + 32u);
            HVX_Vector vb1 = *(const HVX_UVector *)(b + i + 32u);
            acc0 = hvx_fma_qf32(acc0, va0, vb0);
            acc1 = hvx_fma_qf32(acc1, va1, vb1);
        }
        if (i + 32u <= k) {
            HVX_Vector va0 = *(const HVX_UVector *)(a + i);
            HVX_Vector vb0 = *(const HVX_UVector *)(b + i);
            acc0 = hvx_fma_qf32(acc0, va0, vb0);
            i += 32u;
        }
        HVX_Vector total = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc0, acc1));
        sum = hvx_reduce_sum_f32(total);
    }
    for (; i < k; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

/* Dot product of f32 activation row a[0..k) with f16 weight row w[0..k). */
static inline float hvx_dot_f32_f16(const float *a, const uint16_t *w, uint32_t k) {
    uint32_t i = 0u;
    float sum = 0.0f;
    if (k >= 64u) {
        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        for (; i + 64u <= k; i += 64u) {
            HVX_Vector vw_hf = *(const HVX_UVector *)(w + i);
            HVX_VectorPair vw_sf = hvx_f16_to_f32_pair(vw_hf);
            HVX_Vector va0 = *(const HVX_UVector *)(a + i);
            HVX_Vector va1 = *(const HVX_UVector *)(a + i + 32u);
            acc0 = hvx_fma_qf32(acc0, va0, Q6_V_lo_W(vw_sf));
            acc1 = hvx_fma_qf32(acc1, va1, Q6_V_hi_W(vw_sf));
        }
        HVX_Vector total = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc0, acc1));
        sum = hvx_reduce_sum_f32(total);
    }
    for (; i < k; i++) {
        sum += a[i] * f16_to_f32(w[i]);
    }
    return sum;
}

/*
 * Dot product of 4 consecutive 32-element signed int8 blocks (128 bytes total)
 * using a single HVX vrmpy instruction. Writes 4 exact i32 block sums to out4[0..3].
 */
static inline void hvx_dot_i8x128_4blk(const int8_t *a, const int8_t *b, int32_t out4[4]) {
    HVX_Vector va = *(const HVX_UVector *)a;
    HVX_Vector vb = *(const HVX_UVector *)b;
    HVX_Vector p = Q6_Vw_vrmpy_VbVb(va, vb);
    p = Q6_Vw_vadd_VwVw(p, Q6_V_vror_VR(p, 4));
    p = Q6_Vw_vadd_VwVw(p, Q6_V_vror_VR(p, 8));
    p = Q6_Vw_vadd_VwVw(p, Q6_V_vror_VR(p, 16));
    out4[0] = Q6_R_vextract_VR(p, 0);
    out4[1] = Q6_R_vextract_VR(p, 32);
    out4[2] = Q6_R_vextract_VR(p, 64);
    out4[3] = Q6_R_vextract_VR(p, 96);
}

/*
 * Dot product of 4 consecutive 32-element (u8 weight x i8 activation) blocks
 * using a single HVX vrmpy(ub, b) instruction.
 */
static inline void hvx_dot_u8i8x128_4blk(const uint8_t *wu, const int8_t *xi, int32_t out4[4]) {
    HVX_Vector vw = *(const HVX_UVector *)wu;
    HVX_Vector vx = *(const HVX_UVector *)xi;
    HVX_Vector p = Q6_Vw_vrmpy_VubVb(vw, vx);
    p = Q6_Vw_vadd_VwVw(p, Q6_V_vror_VR(p, 4));
    p = Q6_Vw_vadd_VwVw(p, Q6_V_vror_VR(p, 8));
    p = Q6_Vw_vadd_VwVw(p, Q6_V_vror_VR(p, 16));
    out4[0] = Q6_R_vextract_VR(p, 0);
    out4[1] = Q6_R_vextract_VR(p, 32);
    out4[2] = Q6_R_vextract_VR(p, 64);
    out4[3] = Q6_R_vextract_VR(p, 96);
}

/*
 * Dot product of 8 consecutive 16-element signed int8 blocks (128 bytes total)
 * for Q6_K using a single HVX vrmpy(b, b) instruction.
 */
static inline void hvx_dot_i8x128_8blk(const int8_t *a, const int8_t *b, int32_t out8[8]) {
    HVX_Vector va = *(const HVX_UVector *)a;
    HVX_Vector vb = *(const HVX_UVector *)b;
    HVX_Vector p = Q6_Vw_vrmpy_VbVb(va, vb);
    p = Q6_Vw_vadd_VwVw(p, Q6_V_vror_VR(p, 4));
    p = Q6_Vw_vadd_VwVw(p, Q6_V_vror_VR(p, 8));
    out8[0] = Q6_R_vextract_VR(p, 0);
    out8[1] = Q6_R_vextract_VR(p, 16);
    out8[2] = Q6_R_vextract_VR(p, 32);
    out8[3] = Q6_R_vextract_VR(p, 48);
    out8[4] = Q6_R_vextract_VR(p, 64);
    out8[5] = Q6_R_vextract_VR(p, 80);
    out8[6] = Q6_R_vextract_VR(p, 96);
    out8[7] = Q6_R_vextract_VR(p, 112);
}

#else

static inline float hvx_dot_f32(const float *a, const float *b, uint32_t k) {
    float s = 0.0f;
    for (uint32_t i = 0u; i < k; i++) {
        s += a[i] * b[i];
    }
    return s;
}

static inline float hvx_dot_f32_f16(const float *a, const uint16_t *w, uint32_t k) {
    float s = 0.0f;
    for (uint32_t i = 0u; i < k; i++) {
        s += a[i] * f16_to_f32(w[i]);
    }
    return s;
}

static inline void hvx_dot_i8x128_4blk(const int8_t *a, const int8_t *b, int32_t out4[4]) {
    for (int blk = 0; blk < 4; blk++) {
        int32_t s = 0;
        for (int i = 0; i < 32; i++) {
            s += (int32_t)a[blk * 32 + i] * (int32_t)b[blk * 32 + i];
        }
        out4[blk] = s;
    }
}

static inline void hvx_dot_u8i8x128_4blk(const uint8_t *wu, const int8_t *xi, int32_t out4[4]) {
    for (int blk = 0; blk < 4; blk++) {
        int32_t s = 0;
        for (int i = 0; i < 32; i++) {
            s += (int32_t)wu[blk * 32 + i] * (int32_t)xi[blk * 32 + i];
        }
        out4[blk] = s;
    }
}

static inline void hvx_dot_i8x128_8blk(const int8_t *a, const int8_t *b, int32_t out8[8]) {
    for (int blk = 0; blk < 8; blk++) {
        int32_t s = 0;
        for (int i = 0; i < 16; i++) {
            s += (int32_t)a[blk * 16 + i] * (int32_t)b[blk * 16 + i];
        }
        out8[blk] = s;
    }
}

#endif /* VOXASR_USE_HVX */

/* ------------------------------------------------------------------ buffer table */

typedef struct {
    uint8_t *ptr;
    size_t len;
    int writable;
} HtpBuf;

static inline int resolve_buf(
    const HtpBuf *bufs,
    uint32_t n_bufs,
    uint16_t slot,
    uint32_t byte_off,
    size_t need_bytes,
    int want_write,
    uint8_t **out_ptr
) {
    if (slot >= n_bufs) {
        return VOXASR_HTP_ERR_BAD_SLOT;
    }
    const HtpBuf *b = &bufs[slot];
    if (!b->ptr) {
        return VOXASR_HTP_ERR_BAD_SLOT;
    }
    if (want_write && !b->writable) {
        return VOXASR_HTP_ERR_BAD_PARAM;
    }
    if ((size_t)byte_off > b->len || b->len - (size_t)byte_off < need_bytes) {
        return VOXASR_HTP_ERR_BOUNDS;
    }
    *out_ptr = b->ptr + byte_off;
    return VOXASR_HTP_OK;
}

static inline void write_epilogue(
    float *out_row,
    const float *bias,
    uint32_t n,
    uint32_t act,
    int accumulate,
    float acc_scale,
    const float *vals,
    uint32_t col0,
    uint32_t count
) {
    (void)n;
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t col = col0 + i;
        float v = vals[i];
        if (bias) {
            v += bias[col];
        }
        v = apply_act(v, act);
        if (accumulate) {
            out_row[col] += acc_scale * v;
        } else {
            out_row[col] = v;
        }
    }
}

/* ------------------------------------------------------------------ quantizers */

/*
 * Quantize `n_elems` (multiple of 32) f32 activations into Q8_0 blocks of 32,
 * matching voxasr_core::kernels::quantize_row_q8.
 */
static void quantize_f32_to_q8_0(const float *src, uint32_t n_elems, int8_t *q, float *d) {
    uint32_t nb = n_elems >> 5;
    for (uint32_t b = 0u; b < nb; b++) {
        const float *s = src + (b << 5);
        int8_t *qo = q + (b << 5);
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; i++) {
            float a = f32_abs(s[i]);
            if (a > amax) {
                amax = a;
            }
        }
        float dd = amax * (1.0f / 127.0f);
        float id = (amax != 0.0f) ? (127.0f * fast_rcp(amax)) : 0.0f;
        for (uint32_t i = 0u; i < 32u; i++) {
            int32_t v = round_ties_even_i32(s[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qo[i] = (int8_t)v;
        }
        d[b] = f16_to_f32(f32_to_f16(dd));
    }
}

/*
 * Quantize `n_elems` (multiple of 256) f32 activations into Q8_K super-blocks,
 * matching voxasr_core::kquant::quantize_row_q8k.
 */
static void quantize_f32_to_q8_k(const float *src, uint32_t n_elems, int8_t *q, float *d, int32_t *bsums) {
    uint32_t nb = n_elems >> 8;
    for (uint32_t b = 0u; b < nb; b++) {
        const float *s = src + (b << 8);
        int8_t *qo = q + (b << 8);
        int32_t *so = bsums + (b << 4);
        float amax = 0.0f;
        float maxv = 0.0f;
        for (uint32_t i = 0u; i < 256u; i++) {
            float a = f32_abs(s[i]);
            if (a > amax) {
                amax = a;
                maxv = s[i];
            }
        }
        if (amax == 0.0f) {
            for (uint32_t i = 0u; i < 256u; i++) qo[i] = 0;
            for (uint32_t g = 0u; g < 16u; g++) so[g] = 0;
            d[b] = 0.0f;
            continue;
        }
        float iscale = -127.0f * fast_rcp(maxv);
        for (uint32_t g = 0u; g < 16u; g++) {
            int32_t sum = 0;
            for (uint32_t i = 0u; i < 16u; i++) {
                uint32_t idx = (g << 4) + i;
                int32_t v = round_ties_even_i32(iscale * s[idx]);
                if (v > 127) v = 127;
                if (v < -128) v = -128;
                qo[idx] = (int8_t)v;
                sum += v;
            }
            so[g] = sum;
        }
        d[b] = fast_rcp(iscale);
    }
}

static inline void scale_min_k4(uint32_t j, const uint8_t *sc, uint8_t *s_out, uint8_t *m_out) {
    if (j < 4u) {
        *s_out = (uint8_t)(sc[j] & 63u);
        *m_out = (uint8_t)(sc[j + 4u] & 63u);
    } else {
        *s_out = (uint8_t)((sc[j + 4u] & 0xfu) | ((sc[j - 4u] >> 6) << 4));
        *m_out = (uint8_t)((sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4));
    }
}

/* ------------------------------------------------------------------ kernels */

static int op_matmul_f32(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t m = op->dim0, n = op->dim1, k = op->dim2;
    uint32_t act = op->flags & VOXASR_HTP_ACT_MASK;
    int has_bias = (op->flags & VOXASR_HTP_MM_HAS_BIAS) != 0u;
    int accumulate = (op->flags & VOXASR_HTP_MM_ACCUMULATE) != 0u;
    float acc_scale = f32_from_bits(op->param0);

    uint8_t *px = NULL, *pw = NULL, *pb = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)m * k * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, (size_t)n * k * 4u, 0, &pw);
    if (err) return err;
    if (has_bias) {
        err = resolve_buf(bufs, n_bufs, op->slot_c, op->off_c, (size_t)n * 4u, 0, &pb);
        if (err) return err;
    }
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)m * n * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    const float *w = (const float *)pw;
    const float *bias = (const float *)pb;
    float *out = (float *)po;

    for (uint32_t r = 0u; r < m; r++) {
        const float *xr = x + (size_t)r * k;
        float *orow = out + (size_t)r * n;
        for (uint32_t col = 0u; col < n; col++) {
            float v = hvx_dot_f32(xr, w + (size_t)col * k, k);
            if (bias) v += bias[col];
            v = apply_act(v, act);
            if (accumulate) {
                orow[col] += acc_scale * v;
            } else {
                orow[col] = v;
            }
        }
    }
    return VOXASR_HTP_OK;
}

static int op_matmul_f16(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t m = op->dim0, n = op->dim1, k = op->dim2;
    uint32_t act = op->flags & VOXASR_HTP_ACT_MASK;
    int has_bias = (op->flags & VOXASR_HTP_MM_HAS_BIAS) != 0u;
    int accumulate = (op->flags & VOXASR_HTP_MM_ACCUMULATE) != 0u;
    float acc_scale = f32_from_bits(op->param0);

    uint8_t *px = NULL, *pw = NULL, *pb = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)m * k * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, (size_t)n * k * 2u, 0, &pw);
    if (err) return err;
    if (has_bias) {
        err = resolve_buf(bufs, n_bufs, op->slot_c, op->off_c, (size_t)n * 4u, 0, &pb);
        if (err) return err;
    }
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)m * n * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    const uint16_t *w = (const uint16_t *)pw;
    const float *bias = (const float *)pb;
    float *out = (float *)po;

    for (uint32_t r = 0u; r < m; r++) {
        const float *xr = x + (size_t)r * k;
        float *orow = out + (size_t)r * n;
        for (uint32_t col = 0u; col < n; col++) {
            float v = hvx_dot_f32_f16(xr, w + (size_t)col * k, k);
            if (bias) v += bias[col];
            v = apply_act(v, act);
            if (accumulate) {
                orow[col] += acc_scale * v;
            } else {
                orow[col] = v;
            }
        }
    }
    return VOXASR_HTP_OK;
}

/*
 * Repacked Q8_0 matmul:
 *   weight buffer at off_b holds:
 *     - int8_t wq[n * k] at offset 0
 *     - uint16_t wd[n * (k / 32)] at byte offset op->dim3
 */
static int op_matmul_q8_0(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t m = op->dim0, n = op->dim1, k = op->dim2, scale_off = op->dim3;
    if ((k & 31u) != 0u) {
        return VOXASR_HTP_ERR_BAD_PARAM;
    }
    uint32_t nb = k >> 5;
    uint32_t act = op->flags & VOXASR_HTP_ACT_MASK;
    int has_bias = (op->flags & VOXASR_HTP_MM_HAS_BIAS) != 0u;
    int accumulate = (op->flags & VOXASR_HTP_MM_ACCUMULATE) != 0u;
    float acc_scale = f32_from_bits(op->param0);

    size_t w_need = (size_t)scale_off + (size_t)n * nb * 2u;
    if ((size_t)n * k > (size_t)scale_off) {
        return VOXASR_HTP_ERR_BAD_PARAM;
    }

    uint8_t *px = NULL, *pw = NULL, *pb = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)m * k * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, w_need, 0, &pw);
    if (err) return err;
    if (has_bias) {
        err = resolve_buf(bufs, n_bufs, op->slot_c, op->off_c, (size_t)n * 4u, 0, &pb);
        if (err) return err;
    }
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)m * n * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    const int8_t *wq = (const int8_t *)pw;
    const uint16_t *wd = (const uint16_t *)(pw + scale_off);
    const float *bias = (const float *)pb;
    float *out = (float *)po;

    /* 4096-element stack tile (~4.6 KiB): quantizes whole row once for k <= 4096. */
    enum { K_TILE = 4096, N_TILE = 64 };
    int8_t xq[K_TILE] __attribute__((aligned(128)));
    float xd[K_TILE >> 5];
    float acc[N_TILE];

    for (uint32_t r = 0u; r < m; r++) {
        const float *xr = x + (size_t)r * k;
        float *orow = out + (size_t)r * n;

        if (k <= K_TILE) {
            quantize_f32_to_q8_0(xr, k, xq, xd);
            for (uint32_t col = 0u; col < n; col++) {
                const int8_t *wqr = wq + (size_t)col * k;
                const uint16_t *wdr = wd + (size_t)col * nb;
                float sum = 0.0f;
                uint32_t b = 0u;
                for (; b + 4u <= nb; b += 4u) {
                    int32_t d4[4];
                    hvx_dot_i8x128_4blk(xq + (b << 5), wqr + (b << 5), d4);
                    sum += (float)d4[0] * (xd[b + 0u] * f16_to_f32(wdr[b + 0u]));
                    sum += (float)d4[1] * (xd[b + 1u] * f16_to_f32(wdr[b + 1u]));
                    sum += (float)d4[2] * (xd[b + 2u] * f16_to_f32(wdr[b + 2u]));
                    sum += (float)d4[3] * (xd[b + 3u] * f16_to_f32(wdr[b + 3u]));
                }
                for (; b < nb; b++) {
                    int32_t s = 0;
                    const int8_t *xb = xq + (b << 5);
                    const int8_t *wb = wqr + (b << 5);
                    for (uint32_t i = 0u; i < 32u; i++) {
                        s += (int32_t)xb[i] * (int32_t)wb[i];
                    }
                    sum += (float)s * (xd[b] * f16_to_f32(wdr[b]));
                }
                if (bias) sum += bias[col];
                sum = apply_act(sum, act);
                if (accumulate) {
                    orow[col] += acc_scale * sum;
                } else {
                    orow[col] = sum;
                }
            }
        } else {
            for (uint32_t col0 = 0u; col0 < n; col0 += N_TILE) {
                uint32_t cnt = (n - col0 < N_TILE) ? (n - col0) : N_TILE;
                for (uint32_t i = 0u; i < cnt; i++) acc[i] = 0.0f;
                for (uint32_t k0 = 0u; k0 < k; k0 += K_TILE) {
                    uint32_t klen = (k - k0 < K_TILE) ? (k - k0) : K_TILE;
                    uint32_t b0 = k0 >> 5;
                    uint32_t blen = klen >> 5;
                    quantize_f32_to_q8_0(xr + k0, klen, xq, xd);
                    for (uint32_t i = 0u; i < cnt; i++) {
                        uint32_t col = col0 + i;
                        const int8_t *wqr = wq + (size_t)col * k + k0;
                        const uint16_t *wdr = wd + (size_t)col * nb + b0;
                        float sum = acc[i];
                        uint32_t b = 0u;
                        for (; b + 4u <= blen; b += 4u) {
                            int32_t d4[4];
                            hvx_dot_i8x128_4blk(xq + (b << 5), wqr + (b << 5), d4);
                            sum += (float)d4[0] * (xd[b + 0u] * f16_to_f32(wdr[b + 0u]));
                            sum += (float)d4[1] * (xd[b + 1u] * f16_to_f32(wdr[b + 1u]));
                            sum += (float)d4[2] * (xd[b + 2u] * f16_to_f32(wdr[b + 2u]));
                            sum += (float)d4[3] * (xd[b + 3u] * f16_to_f32(wdr[b + 3u]));
                        }
                        for (; b < blen; b++) {
                            int32_t s = 0;
                            const int8_t *xb = xq + (b << 5);
                            const int8_t *wb = wqr + (b << 5);
                            for (uint32_t j = 0u; j < 32u; j++) {
                                s += (int32_t)xb[j] * (int32_t)wb[j];
                            }
                            sum += (float)s * (xd[b] * f16_to_f32(wdr[b]));
                        }
                        acc[i] = sum;
                    }
                }
                write_epilogue(orow, bias, n, act, accumulate, acc_scale, acc, col0, cnt);
            }
        }
    }
    return VOXASR_HTP_OK;
}

/* Raw ggml Q4_K (144 bytes per 256 values) with Q8_K activations and HVX vrmpy(ub, b). */
static float dot_q4k_row_tile(
    const int8_t *xq,
    const float *xd,
    const int32_t *xs,
    const uint8_t *wrow,
    uint32_t nblk
) {
    uint8_t uq[256] __attribute__((aligned(128)));
    float sum = 0.0f;
    for (uint32_t b = 0u; b < nblk; b++) {
        const uint8_t *blk = wrow + (size_t)b * 144u;
        float d = f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
        float dmin = f16_to_f32((uint16_t)(blk[2] | ((uint16_t)blk[3] << 8)));
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;

        for (uint32_t c = 0u; c < 4u; c++) {
            for (uint32_t l = 0u; l < 32u; l++) {
                uint8_t q = qs[c * 32u + l];
                uq[c * 64u + l] = (uint8_t)(q & 0xfu);
                uq[c * 64u + 32u + l] = (uint8_t)(q >> 4);
            }
        }

        int32_t dot8[8];
        hvx_dot_u8i8x128_4blk(uq, xq + (b << 8), &dot8[0]);
        hvx_dot_u8i8x128_4blk(uq + 128, xq + (b << 8) + 128, &dot8[4]);

        int32_t isum = 0;
        int32_t msum = 0;
        const int32_t *sb = xs + (b << 4);
        for (uint32_t j = 0u; j < 8u; j++) {
            uint8_t s_j, m_j;
            scale_min_k4(j, sc, &s_j, &m_j);
            isum += dot8[j] * (int32_t)s_j;
            msum += (sb[2u * j] + sb[2u * j + 1u]) * (int32_t)m_j;
        }
        sum += (float)isum * (d * xd[b]) - (float)msum * (dmin * xd[b]);
    }
    return sum;
}

static int op_matmul_q4_k(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t m = op->dim0, n = op->dim1, k = op->dim2;
    if ((k & 255u) != 0u) return VOXASR_HTP_ERR_BAD_PARAM;
    uint32_t nb = k >> 8;
    uint32_t act = op->flags & VOXASR_HTP_ACT_MASK;
    int has_bias = (op->flags & VOXASR_HTP_MM_HAS_BIAS) != 0u;
    int accumulate = (op->flags & VOXASR_HTP_MM_ACCUMULATE) != 0u;
    float acc_scale = f32_from_bits(op->param0);

    uint8_t *px = NULL, *pw = NULL, *pb = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)m * k * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, (size_t)n * nb * 144u, 0, &pw);
    if (err) return err;
    if (has_bias) {
        err = resolve_buf(bufs, n_bufs, op->slot_c, op->off_c, (size_t)n * 4u, 0, &pb);
        if (err) return err;
    }
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)m * n * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    const float *bias = (const float *)pb;
    float *out = (float *)po;

    enum { K_TILE = 4096, N_TILE = 64 };
    int8_t xq[K_TILE] __attribute__((aligned(128)));
    float xd[K_TILE >> 8];
    int32_t xs[(K_TILE >> 8) * 16];
    float acc[N_TILE];

    for (uint32_t r = 0u; r < m; r++) {
        const float *xr = x + (size_t)r * k;
        float *orow = out + (size_t)r * n;
        if (k <= K_TILE) {
            quantize_f32_to_q8_k(xr, k, xq, xd, xs);
            for (uint32_t col = 0u; col < n; col++) {
                float sum = dot_q4k_row_tile(xq, xd, xs, pw + (size_t)col * nb * 144u, nb);
                if (bias) sum += bias[col];
                sum = apply_act(sum, act);
                if (accumulate) orow[col] += acc_scale * sum;
                else orow[col] = sum;
            }
        } else {
            for (uint32_t col0 = 0u; col0 < n; col0 += N_TILE) {
                uint32_t cnt = (n - col0 < N_TILE) ? (n - col0) : N_TILE;
                for (uint32_t i = 0u; i < cnt; i++) acc[i] = 0.0f;
                for (uint32_t k0 = 0u; k0 < k; k0 += K_TILE) {
                    uint32_t klen = (k - k0 < K_TILE) ? (k - k0) : K_TILE;
                    uint32_t b0 = k0 >> 8;
                    uint32_t blen = klen >> 8;
                    quantize_f32_to_q8_k(xr + k0, klen, xq, xd, xs);
                    for (uint32_t i = 0u; i < cnt; i++) {
                        uint32_t col = col0 + i;
                        acc[i] += dot_q4k_row_tile(xq, xd, xs, pw + ((size_t)col * nb + b0) * 144u, blen);
                    }
                }
                write_epilogue(orow, bias, n, act, accumulate, acc_scale, acc, col0, cnt);
            }
        }
    }
    return VOXASR_HTP_OK;
}

/* Raw ggml Q5_K (176 bytes per 256 values) with Q8_K activations and HVX vrmpy(ub, b). */
static float dot_q5k_row_tile(
    const int8_t *xq,
    const float *xd,
    const int32_t *xs,
    const uint8_t *wrow,
    uint32_t nblk
) {
    uint8_t uq[256] __attribute__((aligned(128)));
    float sum = 0.0f;
    for (uint32_t b = 0u; b < nblk; b++) {
        const uint8_t *blk = wrow + (size_t)b * 176u;
        float d = f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
        float dmin = f16_to_f32((uint16_t)(blk[2] | ((uint16_t)blk[3] << 8)));
        const uint8_t *sc = blk + 4;
        const uint8_t *qh = blk + 16;
        const uint8_t *qs = blk + 48;

        for (uint32_t j = 0u; j < 8u; j++) {
            const uint8_t *qsrc = qs + (j >> 1) * 32u;
            uint32_t shift_hi = j;
            int odd = (int)(j & 1u);
            for (uint32_t l = 0u; l < 32u; l++) {
                uint8_t lo = odd ? (uint8_t)(qsrc[l] >> 4) : (uint8_t)(qsrc[l] & 0xfu);
                uint8_t hi = (uint8_t)(((qh[l] >> shift_hi) & 1u) << 4);
                uq[j * 32u + l] = (uint8_t)(lo | hi);
            }
        }

        int32_t dot8[8];
        hvx_dot_u8i8x128_4blk(uq, xq + (b << 8), &dot8[0]);
        hvx_dot_u8i8x128_4blk(uq + 128, xq + (b << 8) + 128, &dot8[4]);

        int32_t isum = 0;
        int32_t msum = 0;
        const int32_t *sb = xs + (b << 4);
        for (uint32_t j = 0u; j < 8u; j++) {
            uint8_t s_j, m_j;
            scale_min_k4(j, sc, &s_j, &m_j);
            isum += dot8[j] * (int32_t)s_j;
            msum += (sb[2u * j] + sb[2u * j + 1u]) * (int32_t)m_j;
        }
        sum += (float)isum * (d * xd[b]) - (float)msum * (dmin * xd[b]);
    }
    return sum;
}

static int op_matmul_q5_k(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t m = op->dim0, n = op->dim1, k = op->dim2;
    if ((k & 255u) != 0u) return VOXASR_HTP_ERR_BAD_PARAM;
    uint32_t nb = k >> 8;
    uint32_t act = op->flags & VOXASR_HTP_ACT_MASK;
    int has_bias = (op->flags & VOXASR_HTP_MM_HAS_BIAS) != 0u;
    int accumulate = (op->flags & VOXASR_HTP_MM_ACCUMULATE) != 0u;
    float acc_scale = f32_from_bits(op->param0);

    uint8_t *px = NULL, *pw = NULL, *pb = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)m * k * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, (size_t)n * nb * 176u, 0, &pw);
    if (err) return err;
    if (has_bias) {
        err = resolve_buf(bufs, n_bufs, op->slot_c, op->off_c, (size_t)n * 4u, 0, &pb);
        if (err) return err;
    }
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)m * n * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    const float *bias = (const float *)pb;
    float *out = (float *)po;

    enum { K_TILE = 4096, N_TILE = 64 };
    int8_t xq[K_TILE] __attribute__((aligned(128)));
    float xd[K_TILE >> 8];
    int32_t xs[(K_TILE >> 8) * 16];
    float acc[N_TILE];

    for (uint32_t r = 0u; r < m; r++) {
        const float *xr = x + (size_t)r * k;
        float *orow = out + (size_t)r * n;
        if (k <= K_TILE) {
            quantize_f32_to_q8_k(xr, k, xq, xd, xs);
            for (uint32_t col = 0u; col < n; col++) {
                float sum = dot_q5k_row_tile(xq, xd, xs, pw + (size_t)col * nb * 176u, nb);
                if (bias) sum += bias[col];
                sum = apply_act(sum, act);
                if (accumulate) orow[col] += acc_scale * sum;
                else orow[col] = sum;
            }
        } else {
            for (uint32_t col0 = 0u; col0 < n; col0 += N_TILE) {
                uint32_t cnt = (n - col0 < N_TILE) ? (n - col0) : N_TILE;
                for (uint32_t i = 0u; i < cnt; i++) acc[i] = 0.0f;
                for (uint32_t k0 = 0u; k0 < k; k0 += K_TILE) {
                    uint32_t klen = (k - k0 < K_TILE) ? (k - k0) : K_TILE;
                    uint32_t b0 = k0 >> 8;
                    uint32_t blen = klen >> 8;
                    quantize_f32_to_q8_k(xr + k0, klen, xq, xd, xs);
                    for (uint32_t i = 0u; i < cnt; i++) {
                        uint32_t col = col0 + i;
                        acc[i] += dot_q5k_row_tile(xq, xd, xs, pw + ((size_t)col * nb + b0) * 176u, blen);
                    }
                }
                write_epilogue(orow, bias, n, act, accumulate, acc_scale, acc, col0, cnt);
            }
        }
    }
    return VOXASR_HTP_OK;
}

/*
 * Repacked Q6_K matmul:
 *   weight buffer at off_b holds:
 *     - int8_t wq[n * k] (q - 32, signed) at offset 0
 *     - float wsc[n * (k / 16)] (d * sc) at byte offset op->dim3
 */
static float dot_q6k_row_tile(
    const int8_t *xq,
    const float *xd,
    const int8_t *wqr,
    const float *wscr,
    uint32_t nblk
) {
    float sum = 0.0f;
    for (uint32_t b = 0u; b < nblk; b++) {
        int32_t d0[8], d1[8];
        hvx_dot_i8x128_8blk(xq + (b << 8), wqr + (b << 8), d0);
        hvx_dot_i8x128_8blk(xq + (b << 8) + 128, wqr + (b << 8) + 128, d1);
        const float *sc = wscr + (b << 4);
        float bsum = 0.0f;
        for (uint32_t j = 0u; j < 8u; j++) {
            bsum += (float)d0[j] * sc[j];
            bsum += (float)d1[j] * sc[j + 8u];
        }
        sum += bsum * xd[b];
    }
    return sum;
}

static int op_matmul_q6_k(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t m = op->dim0, n = op->dim1, k = op->dim2, scale_off = op->dim3;
    if ((k & 255u) != 0u) return VOXASR_HTP_ERR_BAD_PARAM;
    uint32_t nb = k >> 8;
    uint32_t nsc = k >> 4;
    uint32_t act = op->flags & VOXASR_HTP_ACT_MASK;
    int has_bias = (op->flags & VOXASR_HTP_MM_HAS_BIAS) != 0u;
    int accumulate = (op->flags & VOXASR_HTP_MM_ACCUMULATE) != 0u;
    float acc_scale = f32_from_bits(op->param0);

    size_t w_need = (size_t)scale_off + (size_t)n * nsc * 4u;
    if ((size_t)n * k > (size_t)scale_off) return VOXASR_HTP_ERR_BAD_PARAM;

    uint8_t *px = NULL, *pw = NULL, *pb = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)m * k * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, w_need, 0, &pw);
    if (err) return err;
    if (has_bias) {
        err = resolve_buf(bufs, n_bufs, op->slot_c, op->off_c, (size_t)n * 4u, 0, &pb);
        if (err) return err;
    }
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)m * n * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    const int8_t *wq = (const int8_t *)pw;
    const float *wsc = (const float *)(pw + scale_off);
    const float *bias = (const float *)pb;
    float *out = (float *)po;

    enum { K_TILE = 4096, N_TILE = 64 };
    int8_t xq[K_TILE] __attribute__((aligned(128)));
    float xd[K_TILE >> 8];
    int32_t xs[(K_TILE >> 8) * 16];
    float acc[N_TILE];

    for (uint32_t r = 0u; r < m; r++) {
        const float *xr = x + (size_t)r * k;
        float *orow = out + (size_t)r * n;
        if (k <= K_TILE) {
            quantize_f32_to_q8_k(xr, k, xq, xd, xs);
            for (uint32_t col = 0u; col < n; col++) {
                float sum = dot_q6k_row_tile(xq, xd, wq + (size_t)col * k, wsc + (size_t)col * nsc, nb);
                if (bias) sum += bias[col];
                sum = apply_act(sum, act);
                if (accumulate) orow[col] += acc_scale * sum;
                else orow[col] = sum;
            }
        } else {
            for (uint32_t col0 = 0u; col0 < n; col0 += N_TILE) {
                uint32_t cnt = (n - col0 < N_TILE) ? (n - col0) : N_TILE;
                for (uint32_t i = 0u; i < cnt; i++) acc[i] = 0.0f;
                for (uint32_t k0 = 0u; k0 < k; k0 += K_TILE) {
                    uint32_t klen = (k - k0 < K_TILE) ? (k - k0) : K_TILE;
                    uint32_t blen = klen >> 8;
                    quantize_f32_to_q8_k(xr + k0, klen, xq, xd, xs);
                    for (uint32_t i = 0u; i < cnt; i++) {
                        uint32_t col = col0 + i;
                        acc[i] += dot_q6k_row_tile(
                            xq, xd,
                            wq + (size_t)col * k + k0,
                            wsc + (size_t)col * nsc + (k0 >> 4),
                            blen
                        );
                    }
                }
                write_epilogue(orow, bias, n, act, accumulate, acc_scale, acc, col0, cnt);
            }
        }
    }
    return VOXASR_HTP_OK;
}

static int op_layer_norm(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t rows = op->dim0, cols = op->dim1;
    if (cols == 0u) return VOXASR_HTP_ERR_BAD_PARAM;
    float eps = f32_from_bits(op->param0);

    uint8_t *px = NULL, *pg = NULL, *pb = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)rows * cols * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, (size_t)cols * 4u, 0, &pg);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_c, op->off_c, (size_t)cols * 4u, 0, &pb);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)rows * cols * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    const float *gamma = (const float *)pg;
    const float *beta = (const float *)pb;
    float *out = (float *)po;
    float inv_cols = fast_rcp((float)cols);

    for (uint32_t r = 0u; r < rows; r++) {
        const float *xr = x + (size_t)r * cols;
        float *orow = out + (size_t)r * cols;
        float sum = 0.0f;
        uint32_t c = 0u;
#if VOXASR_USE_HVX
        if (cols >= 32u) {
            HVX_Vector vacc = Q6_V_vzero();
            for (; c + 32u <= cols; c += 32u) {
                HVX_Vector vx = *(const HVX_UVector *)(xr + c);
                vacc = Q6_Vqf32_vadd_Vqf32Vsf(vacc, vx);
            }
            sum = hvx_reduce_sum_f32(Q6_Vsf_equals_Vqf32(vacc));
        }
#endif
        for (; c < cols; c++) sum += xr[c];
        float mean = sum * inv_cols;

        float var = 0.0f;
        c = 0u;
#if VOXASR_USE_HVX
        if (cols >= 32u) {
            HVX_Vector vmean = hvx_splat_f32(mean);
            HVX_Vector vacc = Q6_V_vzero();
            for (; c + 32u <= cols; c += 32u) {
                HVX_Vector vx = *(const HVX_UVector *)(xr + c);
                HVX_Vector vd = hvx_sub_f32(vx, vmean);
                vacc = hvx_fma_qf32(vacc, vd, vd);
            }
            var = hvx_reduce_sum_f32(Q6_Vsf_equals_Vqf32(vacc));
        }
#endif
        for (; c < cols; c++) {
            float d = xr[c] - mean;
            var += d * d;
        }
        float inv = fast_rsqrt(var * inv_cols + eps);

        c = 0u;
#if VOXASR_USE_HVX
        if (cols >= 32u) {
            HVX_Vector vmean = hvx_splat_f32(mean);
            HVX_Vector vinv = hvx_splat_f32(inv);
            for (; c + 32u <= cols; c += 32u) {
                HVX_Vector vx = *(const HVX_UVector *)(xr + c);
                HVX_Vector vg = *(const HVX_UVector *)(gamma + c);
                HVX_Vector vb = *(const HVX_UVector *)(beta + c);
                HVX_Vector vn = hvx_mul_f32(hvx_sub_f32(vx, vmean), vinv);
                HVX_Vector vr = hvx_add_f32(hvx_mul_f32(vn, vg), vb);
                *(HVX_UVector *)(orow + c) = vr;
            }
        }
#endif
        for (; c < cols; c++) {
            orow[c] = (xr[c] - mean) * inv * gamma[c] + beta[c];
        }
    }
    return VOXASR_HTP_OK;
}

static int op_rms_norm(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t rows = op->dim0, cols = op->dim1;
    if (cols == 0u) return VOXASR_HTP_ERR_BAD_PARAM;
    float eps = f32_from_bits(op->param0);

    uint8_t *px = NULL, *pg = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)rows * cols * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, (size_t)cols * 4u, 0, &pg);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)rows * cols * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    const float *gamma = (const float *)pg;
    float *out = (float *)po;
    float inv_cols = fast_rcp((float)cols);

    for (uint32_t r = 0u; r < rows; r++) {
        const float *xr = x + (size_t)r * cols;
        float *orow = out + (size_t)r * cols;
        float ss = hvx_dot_f32(xr, xr, cols);
        float inv = fast_rsqrt(ss * inv_cols + eps);

        uint32_t c = 0u;
#if VOXASR_USE_HVX
        if (cols >= 32u) {
            HVX_Vector vinv = hvx_splat_f32(inv);
            for (; c + 32u <= cols; c += 32u) {
                HVX_Vector vx = *(const HVX_UVector *)(xr + c);
                HVX_Vector vg = *(const HVX_UVector *)(gamma + c);
                HVX_Vector vr = hvx_mul_f32(hvx_mul_f32(vx, vinv), vg);
                *(HVX_UVector *)(orow + c) = vr;
            }
        }
#endif
        for (; c < cols; c++) {
            orow[c] = xr[c] * inv * gamma[c];
        }
    }
    return VOXASR_HTP_OK;
}

static int op_glu(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op, int swiglu) {
    uint32_t rows = op->dim0, cols = op->dim1;
    uint8_t *px = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)rows * 2u * cols * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)rows * cols * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    float *out = (float *)po;
    for (uint32_t r = 0u; r < rows; r++) {
        const float *a = x + (size_t)r * 2u * cols;
        const float *b = a + cols;
        float *o = out + (size_t)r * cols;
        if (swiglu) {
            for (uint32_t c = 0u; c < cols; c++) {
                o[c] = fast_silu(a[c]) * b[c];
            }
        } else {
            for (uint32_t c = 0u; c < cols; c++) {
                o[c] = a[c] * fast_sigmoid(b[c]);
            }
        }
    }
    return VOXASR_HTP_OK;
}

static int op_rope(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op, int interleaved) {
    uint32_t rows = op->dim0, heads = op->dim1, dk = op->dim2;
    if ((dk & 1u) != 0u) return VOXASR_HTP_ERR_BAD_PARAM;
    uint32_t half = dk >> 1;
    uint32_t d = heads * dk;

    uint8_t *px = NULL, *pt = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)rows * d * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, (size_t)rows * dk * 4u, 0, &pt);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)rows * d * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    const float *tab = (const float *)pt;
    float *out = (float *)po;

    for (uint32_t r = 0u; r < rows; r++) {
        const float *cos_row = tab + (size_t)r * dk;
        const float *sin_row = cos_row + half;
        for (uint32_t h = 0u; h < heads; h++) {
            const float *xh = x + (size_t)r * d + (size_t)h * dk;
            float *oh = out + (size_t)r * d + (size_t)h * dk;
            if (interleaved) {
                for (uint32_t e = 0u; e < half; e++) {
                    float a = xh[2u * e];
                    float b = xh[2u * e + 1u];
                    float c = cos_row[e];
                    float s = sin_row[e];
                    oh[2u * e] = a * c - b * s;
                    oh[2u * e + 1u] = a * s + b * c;
                }
            } else {
                for (uint32_t e = 0u; e < half; e++) {
                    float a = xh[e];
                    float b = xh[e + half];
                    float c = cos_row[e];
                    float s = sin_row[e];
                    oh[e] = a * c - b * s;
                    oh[e + half] = b * c + a * s;
                }
            }
        }
    }
    return VOXASR_HTP_OK;
}

static int op_softmax(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t rows = op->dim0, cols = op->dim1;
    if (cols == 0u) return VOXASR_HTP_ERR_BAD_PARAM;

    uint8_t *px = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)rows * cols * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)rows * cols * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    float *out = (float *)po;
    for (uint32_t r = 0u; r < rows; r++) {
        const float *xr = x + (size_t)r * cols;
        float *orow = out + (size_t)r * cols;
        float mx = xr[0];
        for (uint32_t c = 1u; c < cols; c++) {
            if (xr[c] > mx) mx = xr[c];
        }
        float sum = 0.0f;
        for (uint32_t c = 0u; c < cols; c++) {
            float e = fast_exp(xr[c] - mx);
            orow[c] = e;
            sum += e;
        }
        float inv = fast_rcp(sum);
        uint32_t c = 0u;
#if VOXASR_USE_HVX
        if (cols >= 32u) {
            HVX_Vector vinv = hvx_splat_f32(inv);
            for (; c + 32u <= cols; c += 32u) {
                HVX_Vector vo = *(const HVX_UVector *)(orow + c);
                *(HVX_UVector *)(orow + c) = hvx_mul_f32(vo, vinv);
            }
        }
#endif
        for (; c < cols; c++) {
            orow[c] *= inv;
        }
    }
    return VOXASR_HTP_OK;
}

/*
 * Depthwise 1-D convolution over time:
 *   x, out: [t][c]
 *   w: [c][kw]
 *   If VOXASR_HTP_DW_BN_SILU: scale[c] in slot_c, shift[c] in slot_d, applies silu(y * scale + shift)
 *   Else: optional bias[c] in slot_c
 */
static int op_dwconv1d(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t t = op->dim0, c = op->dim1, kw = op->dim2, left = op->dim3;
    int bn_silu = (op->flags & VOXASR_HTP_DW_BN_SILU) != 0u;
    int has_bias = (op->flags & VOXASR_HTP_DW_HAS_BIAS) != 0u;

    uint8_t *px = NULL, *pw = NULL, *pc = NULL, *pd = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)t * c * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, (size_t)c * kw * 4u, 0, &pw);
    if (err) return err;
    if (bn_silu) {
        err = resolve_buf(bufs, n_bufs, op->slot_c, op->off_c, (size_t)c * 4u, 0, &pc);
        if (err) return err;
        err = resolve_buf(bufs, n_bufs, op->slot_d, op->off_d, (size_t)c * 4u, 0, &pd);
        if (err) return err;
    } else if (has_bias) {
        err = resolve_buf(bufs, n_bufs, op->slot_c, op->off_c, (size_t)c * 4u, 0, &pc);
        if (err) return err;
    }
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)t * c * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    const float *w = (const float *)pw;
    const float *sc_or_bias = (const float *)pc;
    const float *shift = (const float *)pd;
    float *out = (float *)po;

    for (uint32_t frame = 0u; frame < t; frame++) {
        float *orow = out + (size_t)frame * c;
        for (uint32_t ch = 0u; ch < c; ch++) {
            const float *wch = w + (size_t)ch * kw;
            float acc = 0.0f;
            for (uint32_t j = 0u; j < kw; j++) {
                int32_t src_t = (int32_t)frame + (int32_t)j - (int32_t)left;
                if (src_t >= 0 && (uint32_t)src_t < t) {
                    acc += x[(size_t)src_t * c + ch] * wch[j];
                }
            }
            if (bn_silu) {
                orow[ch] = fast_silu(acc * sc_or_bias[ch] + shift[ch]);
            } else if (sc_or_bias) {
                orow[ch] = acc + sc_or_bias[ch];
            } else {
                orow[ch] = acc;
            }
        }
    }
    return VOXASR_HTP_OK;
}

static int op_activate(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t n = op->dim0;
    uint32_t act = op->flags & VOXASR_HTP_ACT_MASK;
    uint8_t *px = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)n * 4u, 0, &px);
    if (err) return err;
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)n * 4u, 1, &po);
    if (err) return err;

    const float *x = (const float *)px;
    float *out = (float *)po;
    for (uint32_t i = 0u; i < n; i++) {
        out[i] = apply_act(x[i], act);
    }
    return VOXASR_HTP_OK;
}

static int op_elementwise(const HtpBuf *bufs, uint32_t n_bufs, const VoxasrHtpOp *op) {
    uint32_t n = op->dim0;
    uint32_t kind = op->flags;
    uint8_t *pa = NULL, *pb = NULL, *po = NULL;
    int err = resolve_buf(bufs, n_bufs, op->slot_a, op->off_a, (size_t)n * 4u, 0, &pa);
    if (err) return err;
    if (kind != VOXASR_HTP_ELEM_ADD) {
        err = resolve_buf(bufs, n_bufs, op->slot_b, op->off_b, (size_t)n * 4u, 0, &pb);
        if (err) return err;
    }
    err = resolve_buf(bufs, n_bufs, op->slot_out, op->off_out, (size_t)n * 4u, 1, &po);
    if (err) return err;

    const float *a = (const float *)pa;
    const float *b = (const float *)pb;
    float *out = (float *)po;
    uint32_t i = 0u;

    if (kind == VOXASR_HTP_ELEM_ADD) {
#if VOXASR_USE_HVX
        for (; i + 32u <= n; i += 32u) {
            HVX_Vector va = *(const HVX_UVector *)(a + i);
            HVX_Vector vo = *(const HVX_UVector *)(out + i);
            *(HVX_UVector *)(out + i) = hvx_add_f32(vo, va);
        }
#endif
        for (; i < n; i++) out[i] += a[i];
        return VOXASR_HTP_OK;
    }
    if (kind == VOXASR_HTP_ELEM_MUL) {
#if VOXASR_USE_HVX
        for (; i + 32u <= n; i += 32u) {
            HVX_Vector va = *(const HVX_UVector *)(a + i);
            HVX_Vector vb = *(const HVX_UVector *)(b + i);
            *(HVX_UVector *)(out + i) = hvx_mul_f32(va, vb);
        }
#endif
        for (; i < n; i++) out[i] = a[i] * b[i];
        return VOXASR_HTP_OK;
    }
    if (kind == VOXASR_HTP_ELEM_SCALE_ADD) {
        float alpha = f32_from_bits(op->param0);
        float beta = f32_from_bits(op->param1);
#if VOXASR_USE_HVX
        HVX_Vector valpha = hvx_splat_f32(alpha);
        HVX_Vector vbeta = hvx_splat_f32(beta);
        for (; i + 32u <= n; i += 32u) {
            HVX_Vector va = *(const HVX_UVector *)(a + i);
            HVX_Vector vb = *(const HVX_UVector *)(b + i);
            *(HVX_UVector *)(out + i) = hvx_add_f32(hvx_mul_f32(valpha, va), hvx_mul_f32(vbeta, vb));
        }
#endif
        for (; i < n; i++) out[i] = alpha * a[i] + beta * b[i];
        return VOXASR_HTP_OK;
    }
    return VOXASR_HTP_ERR_UNSUPPORTED;
}

/* ------------------------------------------------------------------ dispatch */

static uint64_t supported_ops_bitmask(void) {
    return (1ULL << VOXASR_HTP_OP_NOP)
         | (1ULL << VOXASR_HTP_OP_MATMUL_F32)
         | (1ULL << VOXASR_HTP_OP_MATMUL_F16)
         | (1ULL << VOXASR_HTP_OP_MATMUL_Q8_0)
         | (1ULL << VOXASR_HTP_OP_MATMUL_Q4_K)
         | (1ULL << VOXASR_HTP_OP_MATMUL_Q5_K)
         | (1ULL << VOXASR_HTP_OP_MATMUL_Q6_K)
         | (1ULL << VOXASR_HTP_OP_LAYER_NORM)
         | (1ULL << VOXASR_HTP_OP_RMS_NORM)
         | (1ULL << VOXASR_HTP_OP_GLU)
         | (1ULL << VOXASR_HTP_OP_SWIGLU)
         | (1ULL << VOXASR_HTP_OP_ROPE)
         | (1ULL << VOXASR_HTP_OP_ROPE_INTERLEAVED)
         | (1ULL << VOXASR_HTP_OP_SOFTMAX)
         | (1ULL << VOXASR_HTP_OP_DWCONV1D)
         | (1ULL << VOXASR_HTP_OP_ACTIVATE)
         | (1ULL << VOXASR_HTP_OP_ELEMENTWISE);
}

static int handle_ping(uint32_t sc, voxasr_remote_arg_t *pra) {
    if (VOXASR_SCALARS_INBUFS(sc) != 1u || VOXASR_SCALARS_OUTBUFS(sc) != 1u) {
        return VOXASR_HTP_ERR_BAD_PARAM;
    }
    if (!pra || pra[0].buf.nLen < sizeof(VoxasrHtpPingReq) || pra[1].buf.nLen < sizeof(VoxasrHtpPingRsp)) {
        return VOXASR_HTP_ERR_BAD_PARAM;
    }
    const VoxasrHtpPingReq *req = (const VoxasrHtpPingReq *)pra[0].buf.pv;
    VoxasrHtpPingRsp *rsp = (VoxasrHtpPingRsp *)pra[1].buf.pv;
    if (!req || !rsp || req->magic != VOXASR_HTP_MAGIC) {
        return VOXASR_HTP_ERR_BAD_PARAM;
    }

    uint32_t arch = 0u;
#if defined(__HVX_ARCH__)
    arch = (uint32_t)__HVX_ARCH__;
#elif defined(__HEXAGON_ARCH__)
    arch = (uint32_t)__HEXAGON_ARCH__;
#endif

    uint32_t hvx_units = 1u;
#if defined(__hexagon__)
    if (qurt_hvx_get_units) {
        uint32_t u = (qurt_hvx_get_units() >> 8) & 0xffu;
        if (u > 0u) {
            hvx_units = u;
        }
    }
#endif

    rsp->magic = VOXASR_HTP_MAGIC;
    rsp->abi_version = VOXASR_HTP_ABI_VERSION;
    rsp->dsp_arch = arch;
    rsp->hvx_units = hvx_units;
    rsp->hvx_width_bytes = 128u;
    rsp->max_batch_ops = VOXASR_HTP_MAX_BATCH_OPS;
    rsp->supported_ops_mask = supported_ops_bitmask();

    if (req->abi_version != VOXASR_HTP_ABI_VERSION) {
        return VOXASR_HTP_ERR_ABI;
    }
    return VOXASR_HTP_OK;
}

static int handle_exec_batch(uint32_t sc, voxasr_remote_arg_t *pra) {
    uint32_t n_in = VOXASR_SCALARS_INBUFS(sc);
    uint32_t n_out = VOXASR_SCALARS_OUTBUFS(sc);
    if (!pra || n_out < 1u || n_in < n_out) {
        return VOXASR_HTP_ERR_BAD_PARAM;
    }
    uint32_t n_rw = n_out - 1u;
    uint32_t n_ro = n_in - n_out;
    uint32_t n_bufs = n_ro + n_rw;
    if (n_bufs > 16u) {
        return VOXASR_HTP_ERR_BAD_PARAM;
    }
    if (!pra[0].buf.pv || pra[0].buf.nLen < sizeof(VoxasrHtpBatchHeader)) {
        return VOXASR_HTP_ERR_BAD_PARAM;
    }
    if (!pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(VoxasrHtpBatchRsp)) {
        return VOXASR_HTP_ERR_BAD_PARAM;
    }

    const VoxasrHtpBatchHeader *hdr = (const VoxasrHtpBatchHeader *)pra[0].buf.pv;
    VoxasrHtpBatchRsp *rsp = (VoxasrHtpBatchRsp *)pra[n_in].buf.pv;
    rsp->status = VOXASR_HTP_OK;
    rsp->failed_op = 0u;
    rsp->ops_executed = 0u;
    rsp->hvx_locked = 0u;

    if (hdr->magic != VOXASR_HTP_MAGIC) {
        rsp->status = VOXASR_HTP_ERR_BAD_PARAM;
        return VOXASR_HTP_ERR_BAD_PARAM;
    }
    if (hdr->abi_version != VOXASR_HTP_ABI_VERSION) {
        rsp->status = VOXASR_HTP_ERR_ABI;
        return VOXASR_HTP_ERR_ABI;
    }
    if (hdr->n_ops > VOXASR_HTP_MAX_BATCH_OPS) {
        rsp->status = VOXASR_HTP_ERR_BAD_PARAM;
        return VOXASR_HTP_ERR_BAD_PARAM;
    }
    size_t need_cmd = sizeof(VoxasrHtpBatchHeader) + (size_t)hdr->n_ops * sizeof(VoxasrHtpOp);
    if (pra[0].buf.nLen < need_cmd) {
        rsp->status = VOXASR_HTP_ERR_BOUNDS;
        return VOXASR_HTP_ERR_BOUNDS;
    }

    HtpBuf bufs[16];
    for (uint32_t i = 0u; i < n_ro; i++) {
        bufs[i].ptr = (uint8_t *)pra[1u + i].buf.pv;
        bufs[i].len = pra[1u + i].buf.nLen;
        bufs[i].writable = 0;
    }
    for (uint32_t i = 0u; i < n_rw; i++) {
        bufs[n_ro + i].ptr = (uint8_t *)pra[n_in + 1u + i].buf.pv;
        bufs[n_ro + i].len = pra[n_in + 1u + i].buf.nLen;
        bufs[n_ro + i].writable = 1;
    }

    int hvx_locked = 0;
#if defined(__hexagon__)
    if ((hdr->flags & VOXASR_HTP_BATCH_LOCK_HVX) != 0u && qurt_hvx_lock) {
        if (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0) {
            hvx_locked = 1;
            rsp->hvx_locked = 1u;
        }
    }
#endif

    const VoxasrHtpOp *ops = (const VoxasrHtpOp *)((const uint8_t *)pra[0].buf.pv + sizeof(VoxasrHtpBatchHeader));
    int status = VOXASR_HTP_OK;
    for (uint32_t idx = 0u; idx < hdr->n_ops; idx++) {
        const VoxasrHtpOp *op = &ops[idx];
        switch (op->opcode) {
            case VOXASR_HTP_OP_NOP:
                status = VOXASR_HTP_OK;
                break;
            case VOXASR_HTP_OP_MATMUL_F32:
                status = op_matmul_f32(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_MATMUL_F16:
                status = op_matmul_f16(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_MATMUL_Q8_0:
                status = op_matmul_q8_0(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_MATMUL_Q4_K:
                status = op_matmul_q4_k(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_MATMUL_Q5_K:
                status = op_matmul_q5_k(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_MATMUL_Q6_K:
                status = op_matmul_q6_k(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_LAYER_NORM:
                status = op_layer_norm(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_RMS_NORM:
                status = op_rms_norm(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_GLU:
                status = op_glu(bufs, n_bufs, op, 0);
                break;
            case VOXASR_HTP_OP_SWIGLU:
                status = op_glu(bufs, n_bufs, op, 1);
                break;
            case VOXASR_HTP_OP_ROPE:
                status = op_rope(bufs, n_bufs, op, 0);
                break;
            case VOXASR_HTP_OP_ROPE_INTERLEAVED:
                status = op_rope(bufs, n_bufs, op, 1);
                break;
            case VOXASR_HTP_OP_SOFTMAX:
                status = op_softmax(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_DWCONV1D:
                status = op_dwconv1d(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_ACTIVATE:
                status = op_activate(bufs, n_bufs, op);
                break;
            case VOXASR_HTP_OP_ELEMENTWISE:
                status = op_elementwise(bufs, n_bufs, op);
                break;
            default:
                status = VOXASR_HTP_ERR_UNSUPPORTED;
                break;
        }
        if (status != VOXASR_HTP_OK) {
            rsp->status = status;
            rsp->failed_op = idx;
            break;
        }
        rsp->ops_executed = idx + 1u;
    }

#if defined(__hexagon__)
    if (hvx_locked && qurt_hvx_unlock) {
        qurt_hvx_unlock();
    }
#else
    (void)hvx_locked;
#endif
    return status;
}

/*
 * FastRPC stateless skeleton entry point:
 *   URI: file:///.../libvoxasr_htp_vNN.so?voxasr_htp_skel_invoke&_dom=cdsp
 */
__attribute__((visibility("default")))
int voxasr_htp_skel_invoke(uint32_t sc, voxasr_remote_arg_t *pra) {
    switch (VOXASR_SCALARS_METHOD(sc)) {
        case VOXASR_HTP_METHOD_PING:
            return handle_ping(sc, pra);
        case VOXASR_HTP_METHOD_EXEC_BATCH:
            return handle_exec_batch(sc, pra);
        default:
            return VOXASR_HTP_ERR_UNSUPPORTED;
    }
}

/*
 * FastRPC multi-domain handle skeleton entry point (_modver=1.0):
 *   URI: file:///.../libvoxasr_htp_vNN.so?voxasr_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp
 */
__attribute__((visibility("default")))
int voxasr_htp_skel_handle_invoke(uint64_t handle, uint32_t sc, voxasr_remote_arg_t *pra) {
    (void)handle;
    switch (VOXASR_SCALARS_METHOD(sc)) {
        case VOXASR_HTP_HANDLE_METHOD_OPEN:
            if (!pra || VOXASR_SCALARS_OUTHANDLES(sc) < 1u) {
                return VOXASR_HTP_ERR_BAD_PARAM;
            }
            {
                uint32_t out_idx = VOXASR_SCALARS_INBUFS(sc) + VOXASR_SCALARS_OUTBUFS(sc) + VOXASR_SCALARS_INHANDLES(sc);
                pra[out_idx].h64 = 1ULL;
            }
            return VOXASR_HTP_OK;
        case VOXASR_HTP_HANDLE_METHOD_CLOSE:
            return VOXASR_HTP_OK;
        case VOXASR_HTP_HANDLE_METHOD_PING:
            return handle_ping(sc, pra);
        case VOXASR_HTP_HANDLE_METHOD_EXEC_BATCH:
            return handle_exec_batch(sc, pra);
        default:
            return VOXASR_HTP_ERR_UNSUPPORTED;
    }
}
