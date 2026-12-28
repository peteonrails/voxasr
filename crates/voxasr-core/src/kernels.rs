//! CPU kernels: the [`KernelSet`] seam, the portable reference set, weight
//! packing, and the scalar helpers (fast exp, SiLU, sigmoid).
//!
//! A kernel set is a table of safe, shape-checked functions. The portable set
//! here is plain Rust; `voxasr-x86` provides AVX2+FMA+F16C and AVX-512 sets
//! with the same contracts, picked once at startup. Every product kernel
//! adds to `y` one chain of multiply-adds per element over `k` in order, so
//! a product split into slices of `k` is the same chain, and sets differ
//! only by FMA rounding (the portable set fuses only where the target has
//! FMA). The element-wise kernels repeat the scalar reference's operations
//! lane by lane (the fast exp included), so they agree to the bit with it.
//!
//! Weight layout for products: a `[n][k]` matrix is packed once, at load,
//! into panels of 16 output features, `[n_panels][k][16]`, zero rows past
//! `n`, with the panel count rounded up to a multiple of 4. Activations are
//! packed per product into row tiles `[k][rows]` (row `j` at step `c` is
//! `x[c * rows + j]`), zero rows past the end.

use crate::ops::Act;
use crate::v8;

/// Output features per packed panel.
pub const PANEL: usize = 16;
/// Panel counts are rounded up to a multiple of this (for `matvec4`).
pub const PANEL_GROUP: usize = 4;

/// Q8_0 weights packed for the integer kernels: per panel and per block of 32
/// along `k`, 16 f32 scales, 16 i32 corrections (128 times each column's sum,
/// for the unsigned-activation trick), then the int8 values as
/// `[8 groups of 4 k][16 columns][4]`.
pub const Q8_BLOCK_BYTES: usize = 64 + 64 + 512;

/// A table of kernels. See the module comment for layouts.
pub struct KernelSet {
    pub name: &'static str,
    /// Rows of activations per call of `tile_f16`.
    pub tile_rows: usize,
    /// `y[tile_rows][16] += x . w` for x `[k][tile_rows]` and one binary16
    /// panel `w` `[k][16]`, widened exactly. Panics on a shape mismatch.
    pub tile_f16: fn(x: &[f32], w: &[u16], y: &mut [f32]),
    /// Rows of activations per call of `block_f32`.
    pub block_rows: usize,
    /// Consecutive f32 panels per call of `block_f32`.
    pub block_panels: usize,
    /// `y[block_rows][16 * block_panels] += x . w` for x `[k][block_rows]`
    /// and `block_panels` consecutive f32 panels (each `[k][16]`).
    pub block_f32: fn(x: &[f32], w: &[f32], y: &mut [f32]),
    /// One row `x` (`k` values) times four consecutive f32 panels: `y[64] =`.
    pub matvec4_f32: fn(x: &[f32], w: &[f32], y: &mut [f32]),
    /// As `matvec4_f32` for four binary16 panels, widened exactly: the same
    /// FMA chain per output, so the result is bit for bit `matvec4_f32` on
    /// the widened weights.
    pub matvec4_f16: fn(x: &[f32], w: &[u16], y: &mut [f32]),
    /// As `matvec4_f32` for four Q8_0 panels in the decoder's layout (see
    /// `pack_panel_q8w`): `q` `[4][k][16]` int8 values, `d` `[4][k / 32][16]`
    /// scales. Each weight is `q * d`, exact in f32 (8 by 11 significant
    /// bits), so the result is bit for bit `matvec4_f32` on the dequantized
    /// weights.
    pub matvec4_q8w: fn(x: &[f32], q: &[i8], d: &[f32], y: &mut [f32]),
    /// `tile_f16` for one Q8_0 panel in the decoder's layout, dequantized
    /// exactly as in `matvec4_q8w`.
    pub tile_q8w: fn(x: &[f32], q: &[i8], d: &[f32], y: &mut [f32]),
    /// Binary16 to f32, exactly (zeros, subnormals, infinities and NaN payloads kept).
    pub widen: fn(src: &[u16], dst: &mut [f32]),
    /// Rows of activations per call of `tile_q8`.
    pub q8_rows: usize,
    /// `y[q8_rows][16] += x . w` for one Q8 panel (`k / 32` blocks of
    /// `Q8_BLOCK_BYTES`), activations quantized per row and block: `xq`
    /// holds `[k / 32][q8_rows][32]` int8 values (as u8 bits), `xd`
    /// `[k / 32][q8_rows]` scales. Per block, the integer dot product (exact)
    /// is scaled by `w_scale * xd` and added with one FMA.
    pub tile_q8: fn(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]),
    /// One Q8_0-quantized row times four consecutive Q8 panels: `y[64] =`.
    pub matvec4_q8: fn(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]),
    /// Quantize rows `b * rows ..` of `x` (`[t][k]`) into Q8_0 activations
    /// (same contract as `kernels::quantize_rows_q8`).
    pub quantize_rows_q8: fn(x: &[f32], t: usize, k: usize, rows: usize, b: usize, q: &mut [u8], d: &mut [f32]),
    /// Rows of activations per call of `tile_q4k`, `tile_q5k` and `tile_q6k`.
    pub qk_rows: usize,
    /// `y[qk_rows][16] +=` Q8_K activations times one Q4_K panel; the
    /// contract is `kquant::tile_q4k_rows` (exact integer sums, then two
    /// multiply-adds per super-block), so the sets differ only where the
    /// portable set's multiply-add is not fused.
    pub tile_q4k: fn(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]),
    /// As `tile_q4k` for one Q5_K panel (`kquant::tile_q5k_rows`).
    pub tile_q5k: fn(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]),
    /// As `tile_q4k` for one Q6_K panel (`kquant::tile_q6k_rows`).
    pub tile_q6k: fn(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]),
    /// One Q8_K-quantized row times four consecutive Q4_K panels: `y[64] =`.
    pub matvec4_q4k: fn(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]),
    /// One Q8_K-quantized row times four consecutive Q5_K panels: `y[64] =`.
    pub matvec4_q5k: fn(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]),
    /// One Q8_K-quantized row times four consecutive Q6_K panels: `y[64] =`.
    pub matvec4_q6k: fn(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]),
    /// Quantize rows `b * rows ..` of `x` (`[t][k]`) into Q8_K activations
    /// (same contract as `kquant::quantize_rows_q8k`).
    pub quantize_rows_q8k: fn(x: &[f32], t: usize, k: usize, rows: usize, b: usize, q: &mut [u8], d: &mut [f32], s: &mut [i32]),
    /// Optional SIMD single-row Q8_K quantizer matching `kquant::quantize_row_q8k`.
    pub quantize_row_q8k: Option<fn(x: &[f32], q: &mut [u8], d: &mut [f32], s: &mut [i32])>,
    /// Optional fused single-head attention row kernel (keeps q and out in
    /// vector registers across all `0..hi` keys in exact order).
    pub mha_row_fast: Option<fn(q: &[f32], k: &[f32], v: &[f32], stride: usize, off: usize, hi: usize, exp_sum: fn(&mut [f32], f32) -> f32, out: &mut [f32]) -> bool>,
    pub dot: fn(a: &[f32], b: &[f32]) -> f32,
    /// `y += a * x`.
    pub axpy: fn(a: f32, x: &[f32], y: &mut [f32]),
    /// `dst = v` or `dst += accumulate * v`, `v = act(src + bias)`.
    pub epilogue: fn(src: &[f32], bias: Option<&[f32]>, act: Act, accumulate: f32, dst: &mut [f32]),
    /// `out = a * sigmoid(g)`.
    pub glu: fn(a: &[f32], g: &[f32], out: &mut [f32]),
    /// `y = silu(y * scale + shift)`.
    pub bn_silu: fn(y: &mut [f32], scale: &[f32], shift: &[f32]),
    /// `x = exp(x - m)`; returns the sum.
    pub exp_sum: fn(x: &mut [f32], m: f32) -> f32,
    /// `y += a * b`, lane by lane.
    pub mul_acc: fn(a: &[f32], b: &[f32], y: &mut [f32]),
    /// One row: `out = (x - mean) / sqrt(var + eps) * gamma + beta`.
    pub layer_norm: fn(x: &[f32], gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]),
}

/// The portable reference set.
pub static PORTABLE: KernelSet = KernelSet {
    name: "portable",
    tile_rows: 4,
    tile_f16: tile_f16_ref,
    block_rows: 4,
    block_panels: 1,
    block_f32: block_f32_ref,
    matvec4_f32: matvec4_f32_ref,
    matvec4_f16: matvec4_f16_ref,
    matvec4_q8w: matvec4_q8w_ref,
    tile_q8w: tile_q8w_ref,
    widen: widen_ref,
    q8_rows: 4,
    tile_q8: tile_q8_ref,
    matvec4_q8: matvec4_q8_ref,
    quantize_rows_q8,
    qk_rows: 4,
    tile_q4k: tile_q4k_ref,
    tile_q5k: tile_q5k_ref,
    tile_q6k: tile_q6k_ref,
    matvec4_q4k: matvec4_q4k_ref,
    matvec4_q5k: matvec4_q5k_ref,
    matvec4_q6k: matvec4_q6k_ref,
    quantize_rows_q8k: crate::kquant::quantize_rows_q8k,
    quantize_row_q8k: None,
    mha_row_fast: None,
    dot: dot_ref,
    axpy: axpy_ref,
    epilogue: epilogue_ref,
    glu: glu_ref,
    bn_silu: bn_silu_ref,
    exp_sum: exp_sum_ref,
    mul_acc: mul_acc_ref,
    layer_norm: layer_norm_ref,
};

/// e^x for f32, accurate to a few ulp over the range that matters here.
/// x = n ln 2 + r, |r| <= ln2 / 2, e^r by a degree-6 polynomial, 2^n by
/// building the exponent bits. Inputs are clamped to [-87, 88].
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let mut x = x;
    if x > 88.0 {
        x = 88.0;
    }
    if x < -87.0 {
        x = -87.0;
    }
    // Round x / ln2 to the nearest integer with the 1.5 * 2^23 trick.
    let t = x * 1.442_695_f32 + 12_582_912.0;
    let n = t - 12_582_912.0;
    let r = (x - n * 0.693_145_75) - n * 1.428_606_8e-6;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    let bits = ((n as i32) + 127) as u32;
    p * f32::from_bits(bits << 23)
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// GELU's tanh approximation as `x * sigmoid(2y)`, y = sqrt(2/pi) (x +
/// 0.044715 x^3) (since 0.5 (1 + tanh y) = sigmoid(2y)), on the fast `exp`.
/// The vector kernel sets evaluate the same operations in the same order.
#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    let t = (((x * x) * GELU_A + 1.0) * x) * GELU_C2;
    x / (1.0 + exp(0.0 - t))
}

/// 0.044715, and 2 sqrt(2 / pi).
pub const GELU_A: f32 = 0.044_715;
#[allow(clippy::excessive_precision)]
pub const GELU_C2: f32 = 1.595_769_1;

#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    2.0 * sigmoid(2.0 * x) - 1.0
}

/// IEEE half to single, exact for every input (normals, subnormals, inf, NaN).
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1f;
    let man = (h as u32) & 0x3ff;
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: value = man * 2^-24.
        let v = (man as f32) * (1.0 / 16777216.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
}

/// Single to half, round to nearest even (overflow to infinity, NaN kept quiet).
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rest = m & ((1u32 << shift) - 1);
        let mut v = m >> shift;
        if rest > half || (rest == half && (v & 1) == 1) {
            v += 1;
        }
        return sign | v as u16;
    }
    let mut v = ((e as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && (v & 1) == 1) {
        v += 1;
    }
    sign | v as u16
}

// ------------------------------------------------------------- reference set

fn widen_ref(src: &[u16], dst: &mut [f32]) {
    assert!(src.len() == dst.len(), "widen: lengths differ");
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f16_to_f32(s);
    }
}

fn tile_f16_ref(x: &[f32], w: &[u16], y: &mut [f32]) {
    const R: usize = 4;
    assert!(w.len() % PANEL == 0 && x.len() == w.len() / PANEL * R && y.len() == R * PANEL, "tile_f16: shapes");
    let k = w.len() / PANEL;
    let mut acc = [[0.0f32; PANEL]; R];
    for j in 0..R {
        acc[j].copy_from_slice(&y[j * PANEL..(j + 1) * PANEL]);
    }
    for c in 0..k {
        let mut wv = [0.0f32; PANEL];
        for l in 0..PANEL {
            wv[l] = f16_to_f32(w[c * PANEL + l]);
        }
        for j in 0..R {
            let xv = x[c * R + j];
            for l in 0..PANEL {
                acc[j][l] = v8::fmadd(xv, wv[l], acc[j][l]);
            }
        }
    }
    for j in 0..R {
        y[j * PANEL..(j + 1) * PANEL].copy_from_slice(&acc[j]);
    }
}

fn block_f32_ref(x: &[f32], w: &[f32], y: &mut [f32]) {
    const R: usize = 4;
    assert!(w.len() % PANEL == 0 && x.len() == w.len() / PANEL * R && y.len() == R * PANEL, "block_f32: shapes");
    let k = w.len() / PANEL;
    let z = v8::splat(0.0);
    let mut a = [[z, z]; R];
    for j in 0..R {
        a[j][0] = v8::load(&y[j * PANEL..]);
        a[j][1] = v8::load(&y[j * PANEL + 8..]);
    }
    for c in 0..k {
        let w0 = v8::load(&w[c * PANEL..]);
        let w1 = v8::load(&w[c * PANEL + 8..]);
        for j in 0..R {
            let s = v8::splat(x[c * R + j]);
            a[j][0] = v8::fma(s, w0, a[j][0]);
            a[j][1] = v8::fma(s, w1, a[j][1]);
        }
    }
    for j in 0..R {
        v8::store(a[j][0], &mut y[j * PANEL..]);
        v8::store(a[j][1], &mut y[j * PANEL + 8..]);
    }
}

fn matvec4_f32_ref(x: &[f32], w: &[f32], y: &mut [f32]) {
    let k = x.len();
    assert!(w.len() == 4 * k * PANEL && y.len() == 4 * PANEL, "matvec4: shapes");
    for p in 0..4 {
        let pw = &w[p * k * PANEL..(p + 1) * k * PANEL];
        let z = v8::splat(0.0);
        let (mut a0, mut a1) = (z, z);
        for c in 0..k {
            let s = v8::splat(x[c]);
            a0 = v8::fma(s, v8::load(&pw[c * PANEL..]), a0);
            a1 = v8::fma(s, v8::load(&pw[c * PANEL + 8..]), a1);
        }
        v8::store(a0, &mut y[p * PANEL..]);
        v8::store(a1, &mut y[p * PANEL + 8..]);
    }
}

fn matvec4_f16_ref(x: &[f32], w: &[u16], y: &mut [f32]) {
    let k = x.len();
    assert!(w.len() == 4 * k * PANEL && y.len() == 4 * PANEL, "matvec4: shapes");
    let mut wv = [0.0f32; PANEL];
    for p in 0..4 {
        let pw = &w[p * k * PANEL..(p + 1) * k * PANEL];
        let z = v8::splat(0.0);
        let (mut a0, mut a1) = (z, z);
        for c in 0..k {
            for l in 0..PANEL {
                wv[l] = f16_to_f32(pw[c * PANEL + l]);
            }
            let s = v8::splat(x[c]);
            a0 = v8::fma(s, v8::load(&wv[..]), a0);
            a1 = v8::fma(s, v8::load(&wv[8..]), a1);
        }
        v8::store(a0, &mut y[p * PANEL..]);
        v8::store(a1, &mut y[p * PANEL + 8..]);
    }
}

fn matvec4_q8w_ref(x: &[f32], q: &[i8], d: &[f32], y: &mut [f32]) {
    let k = x.len();
    assert!(k % 32 == 0 && q.len() == 4 * k * PANEL && d.len() == 4 * (k / 32) * PANEL && y.len() == 4 * PANEL, "matvec4_q8w: shapes");
    let mut wv = [0.0f32; PANEL];
    for p in 0..4 {
        let pq = &q[p * k * PANEL..(p + 1) * k * PANEL];
        let pd = &d[p * (k / 32) * PANEL..(p + 1) * (k / 32) * PANEL];
        let z = v8::splat(0.0);
        let (mut a0, mut a1) = (z, z);
        for c in 0..k {
            for l in 0..PANEL {
                wv[l] = pq[c * PANEL + l] as f32 * pd[(c / 32) * PANEL + l];
            }
            let s = v8::splat(x[c]);
            a0 = v8::fma(s, v8::load(&wv[..]), a0);
            a1 = v8::fma(s, v8::load(&wv[8..]), a1);
        }
        v8::store(a0, &mut y[p * PANEL..]);
        v8::store(a1, &mut y[p * PANEL + 8..]);
    }
}

fn tile_q8w_ref(x: &[f32], q: &[i8], d: &[f32], y: &mut [f32]) {
    const R: usize = 4;
    let k = q.len() / PANEL;
    assert!(k % 32 == 0 && q.len() == k * PANEL && d.len() == (k / 32) * PANEL && x.len() == k * R && y.len() == R * PANEL, "tile_q8w: shapes");
    let mut acc = [[0.0f32; PANEL]; R];
    for j in 0..R {
        acc[j].copy_from_slice(&y[j * PANEL..(j + 1) * PANEL]);
    }
    for c in 0..k {
        let mut wv = [0.0f32; PANEL];
        for l in 0..PANEL {
            wv[l] = q[c * PANEL + l] as f32 * d[(c / 32) * PANEL + l];
        }
        for j in 0..R {
            let xv = x[c * R + j];
            for l in 0..PANEL {
                acc[j][l] = v8::fmadd(xv, wv[l], acc[j][l]);
            }
        }
    }
    for j in 0..R {
        y[j * PANEL..(j + 1) * PANEL].copy_from_slice(&acc[j]);
    }
}

fn tile_q8_ref(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    const R: usize = 4;
    assert!(w.len() % Q8_BLOCK_BYTES == 0, "tile_q8: shapes");
    let nb = w.len() / Q8_BLOCK_BYTES;
    assert!(xq.len() == nb * R * 32 && xd.len() == nb * R && y.len() == R * PANEL, "tile_q8: shapes");
    let mut acc = [[0.0f32; PANEL]; R];
    for j in 0..R {
        acc[j].copy_from_slice(&y[j * PANEL..(j + 1) * PANEL]);
    }
    for b in 0..nb {
        let blk = &w[b * Q8_BLOCK_BYTES..(b + 1) * Q8_BLOCK_BYTES];
        for j in 0..R {
            let xr = &xq[(b * R + j) * 32..(b * R + j + 1) * 32];
            for l in 0..PANEL {
                let mut s: i32 = 0;
                for g in 0..8 {
                    for e in 0..4 {
                        let wv = blk[128 + (g * PANEL + l) * 4 + e] as i8 as i32;
                        s += (xr[g * 4 + e] as i8 as i32) * wv;
                    }
                }
                let sc = f32::from_le_bytes([blk[4 * l], blk[4 * l + 1], blk[4 * l + 2], blk[4 * l + 3]]);
                acc[j][l] = v8::fmadd(s as f32, sc * xd[b * R + j], acc[j][l]);
            }
        }
    }
    for j in 0..R {
        y[j * PANEL..(j + 1) * PANEL].copy_from_slice(&acc[j]);
    }
}

fn tile_q4k_ref(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    crate::kquant::tile_q4k_rows(4, xq, xd, xs, w, y)
}

fn tile_q5k_ref(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    crate::kquant::tile_q5k_rows(4, xq, xd, xs, w, y)
}

fn tile_q6k_ref(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    crate::kquant::tile_q6k_rows(4, xq, xd, xs, w, y)
}

fn matvec4_q8_ref(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q8_BLOCK_BYTES) == 0, "matvec4_q8: shapes");
    let nb = w.len() / (4 * Q8_BLOCK_BYTES);
    assert!(xq.len() == nb * 32 && xd.len() == nb && y.len() == 4 * PANEL, "matvec4_q8: shapes");
    let plen = nb * Q8_BLOCK_BYTES;
    for p in 0..4 {
        let pw = &w[p * plen..(p + 1) * plen];
        let mut acc = [0.0f32; PANEL];
        for b in 0..nb {
            let blk = &pw[b * Q8_BLOCK_BYTES..(b + 1) * Q8_BLOCK_BYTES];
            let xr = &xq[b * 32..(b + 1) * 32];
            let xdb = xd[b];
            for l in 0..PANEL {
                let mut s: i32 = 0;
                for g in 0..8 {
                    for e in 0..4 {
                        let wv = blk[128 + (g * PANEL + l) * 4 + e] as i8 as i32;
                        s += (xr[g * 4 + e] as i8 as i32) * wv;
                    }
                }
                let sc = f32::from_le_bytes([blk[4 * l], blk[4 * l + 1], blk[4 * l + 2], blk[4 * l + 3]]);
                acc[l] = v8::fmadd(s as f32, sc * xdb, acc[l]);
            }
        }
        y[p * PANEL..(p + 1) * PANEL].copy_from_slice(&acc);
    }
}

fn matvec4_q4k_ref(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    use crate::kquant::Q4K_PANEL_BYTES;
    assert!(w.len() % (4 * Q4K_PANEL_BYTES) == 0, "matvec4_q4k: shapes");
    let nb = w.len() / (4 * Q4K_PANEL_BYTES);
    let plen = nb * Q4K_PANEL_BYTES;
    assert!(y.len() == 4 * PANEL, "matvec4_q4k: shapes");
    y.fill(0.0);
    for p in 0..4 {
        crate::kquant::tile_q4k_rows(1, xq, xd, xs, &w[p * plen..(p + 1) * plen], &mut y[p * PANEL..(p + 1) * PANEL]);
    }
}

fn matvec4_q5k_ref(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    use crate::kquant::Q5K_PANEL_BYTES;
    assert!(w.len() % (4 * Q5K_PANEL_BYTES) == 0, "matvec4_q5k: shapes");
    let nb = w.len() / (4 * Q5K_PANEL_BYTES);
    let plen = nb * Q5K_PANEL_BYTES;
    assert!(y.len() == 4 * PANEL, "matvec4_q5k: shapes");
    y.fill(0.0);
    for p in 0..4 {
        crate::kquant::tile_q5k_rows(1, xq, xd, xs, &w[p * plen..(p + 1) * plen], &mut y[p * PANEL..(p + 1) * PANEL]);
    }
}

fn matvec4_q6k_ref(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    use crate::kquant::Q6K_PANEL_BYTES;
    assert!(w.len() % (4 * Q6K_PANEL_BYTES) == 0, "matvec4_q6k: shapes");
    let nb = w.len() / (4 * Q6K_PANEL_BYTES);
    let plen = nb * Q6K_PANEL_BYTES;
    assert!(y.len() == 4 * PANEL, "matvec4_q6k: shapes");
    y.fill(0.0);
    for p in 0..4 {
        crate::kquant::tile_q6k_rows(1, xq, xd, xs, &w[p * plen..(p + 1) * plen], &mut y[p * PANEL..(p + 1) * PANEL]);
    }
}

fn dot_ref(a: &[f32], b: &[f32]) -> f32 {
    let k = a.len().min(b.len());
    let k8 = k / 8 * 8;
    let mut s0 = v8::splat(0.0);
    let mut s1 = v8::splat(0.0);
    let mut p = 0;
    while p + 16 <= k8 {
        s0 = v8::fma(v8::load(&a[p..]), v8::load(&b[p..]), s0);
        s1 = v8::fma(v8::load(&a[p + 8..]), v8::load(&b[p + 8..]), s1);
        p += 16;
    }
    if p < k8 {
        s0 = v8::fma(v8::load(&a[p..]), v8::load(&b[p..]), s0);
        p += 8;
    }
    let mut s = v8::sum(v8::add(s0, s1));
    while p < k {
        s += a[p] * b[p];
        p += 1;
    }
    s
}

fn axpy_ref(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    for i in 0..n {
        y[i] = v8::fmadd(a, x[i], y[i]);
    }
}

#[inline(always)]
pub fn act_ref(v: f32, act: Act) -> f32 {
    match act {
        Act::None => v,
        Act::Relu => {
            if v > 0.0 {
                v
            } else {
                0.0
            }
        }
        Act::Silu => silu(v),
        Act::Sigmoid => sigmoid(v),
        Act::Gelu => gelu(v),
    }
}

fn epilogue_ref(src: &[f32], bias: Option<&[f32]>, act: Act, accumulate: f32, dst: &mut [f32]) {
    let n = dst.len();
    assert!(src.len() >= n && bias.map(|b| b.len() >= n).unwrap_or(true), "epilogue: shapes");
    for i in 0..n {
        let mut v = src[i];
        if let Some(b) = bias {
            v += b[i];
        }
        v = act_ref(v, act);
        if accumulate != 0.0 {
            dst[i] += accumulate * v;
        } else {
            dst[i] = v;
        }
    }
}

fn glu_ref(a: &[f32], g: &[f32], out: &mut [f32]) {
    let n = out.len();
    assert!(a.len() >= n && g.len() >= n, "glu: shapes");
    for i in 0..n {
        out[i] = a[i] * sigmoid(g[i]);
    }
}

fn bn_silu_ref(y: &mut [f32], scale: &[f32], shift: &[f32]) {
    let n = y.len();
    assert!(scale.len() >= n && shift.len() >= n, "bn_silu: shapes");
    for i in 0..n {
        y[i] = silu(y[i] * scale[i] + shift[i]);
    }
}

fn mul_acc_ref(a: &[f32], b: &[f32], y: &mut [f32]) {
    let n = y.len().min(a.len()).min(b.len());
    for i in 0..n {
        y[i] = v8::fmadd(a[i], b[i], y[i]);
    }
}

fn layer_norm_ref(x: &[f32], gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    let cols = out.len();
    assert!(x.len() >= cols && gamma.len() >= cols && beta.len() >= cols, "layer_norm: shapes");
    let mut mean = 0.0f32;
    for &v in &x[..cols] {
        mean += v;
    }
    mean /= cols as f32;
    let mut var = 0.0f32;
    for &v in &x[..cols] {
        let d = v - mean;
        var += d * d;
    }
    var /= cols as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for c in 0..cols {
        out[c] = (x[c] - mean) * inv * gamma[c] + beta[c];
    }
}

fn exp_sum_ref(x: &mut [f32], m: f32) -> f32 {
    let mut total = 0.0f32;
    for v in x.iter_mut() {
        let e = exp(*v - m);
        *v = e;
        total += e;
    }
    total
}

// ------------------------------------------------------------------ packing

/// Panels for `n` rows: `ceil(n / 16)` rounded up to a multiple of 4.
pub fn panel_count(n: usize) -> usize {
    let p = (n + PANEL - 1) / PANEL;
    (p + PANEL_GROUP - 1) / PANEL_GROUP * PANEL_GROUP
}

/// Panel `p` of a row-major `[n][k]` f32 matrix, into `out` (`[k][16]`).
pub fn pack_panel_f32(w: &[f32], n: usize, k: usize, p: usize, out: &mut [f32]) {
    pack_panel(w, n, k, p, out)
}

/// Panel `p` of a row-major `[n][k]` binary16 matrix (as bits), into `out`
/// (`[k][16]`).
pub fn pack_panel_u16(w: &[u16], n: usize, k: usize, p: usize, out: &mut [u16]) {
    pack_panel(w, n, k, p, out)
}

fn pack_panel<T: Copy + Default>(w: &[T], n: usize, k: usize, p: usize, out: &mut [T]) {
    let r0 = p * PANEL;
    let live = n.saturating_sub(r0).min(PANEL);
    let mut rows: [&[T]; PANEL] = [&[]; PANEL];
    for (l, row) in rows.iter_mut().enumerate().take(live) {
        *row = &w[(r0 + l) * k..(r0 + l + 1) * k];
    }
    for (c, cell) in out[..k * PANEL].as_chunks_mut::<PANEL>().0.iter_mut().enumerate() {
        for l in 0..PANEL {
            cell[l] = if l < live { rows[l][c] } else { T::default() };
        }
    }
}

/// Panel `p` of a row-major `[n][k]` binary16 matrix given as bytes, into
/// `out` (`[k][16]`). Writes run contiguously; reads walk the 16 rows.
pub fn pack_panel_f16(bytes: &[u8], n: usize, k: usize, p: usize, out: &mut [u16]) {
    let r0 = p * PANEL;
    let live = n.saturating_sub(r0).min(PANEL);
    let mut rows: [&[u8]; PANEL] = [&[]; PANEL];
    for (l, row) in rows.iter_mut().enumerate().take(live) {
        *row = &bytes[2 * (r0 + l) * k..2 * (r0 + l + 1) * k];
    }
    for (c, cell) in out[..k * PANEL].as_chunks_mut::<PANEL>().0.iter_mut().enumerate() {
        for l in 0..PANEL {
            cell[l] = if l < live { (rows[l][2 * c] as u16) | ((rows[l][2 * c + 1] as u16) << 8) } else { 0 };
        }
    }
}

/// Panel `p` of a row-major `[n][k]` Q8_0 matrix (ggml blocks of 34 bytes)
/// in the decoder's layout: `q` `[k][16]` int8 values and `d` `[k / 32][16]`
/// scales (zero past row `n`). Either part may be skipped.
pub fn pack_panel_q8w(bytes: &[u8], n: usize, k: usize, p: usize, mut q: Option<&mut [i8]>, mut d: Option<&mut [f32]>) {
    let nb = k / 32;
    let row_bytes = nb * 34;
    for l in 0..PANEL {
        let r = p * PANEL + l;
        for b in 0..nb {
            let src = if r < n { Some(&bytes[r * row_bytes + b * 34..r * row_bytes + (b + 1) * 34]) } else { None };
            if let Some(d) = d.as_deref_mut() {
                d[b * PANEL + l] = match src {
                    Some(s) => f16_to_f32((s[0] as u16) | ((s[1] as u16) << 8)),
                    None => 0.0,
                };
            }
            if let Some(q) = q.as_deref_mut() {
                for i in 0..32 {
                    q[(b * 32 + i) * PANEL + l] = match src {
                        Some(s) => s[2 + i] as i8,
                        None => 0,
                    };
                }
            }
        }
    }
}

/// Panel `p` of a row-major `[n][k]` Q8_0 matrix (ggml blocks of 34 bytes),
/// into `out` (`k / 32` blocks of `Q8_BLOCK_BYTES`, see `KernelSet::tile_q8`).
pub fn pack_panel_q8(bytes: &[u8], n: usize, k: usize, p: usize, out: &mut [u8]) {
    let nb = k / 32;
    let row_bytes = nb * 34;
    for b in 0..nb {
        let blk = &mut out[b * Q8_BLOCK_BYTES..(b + 1) * Q8_BLOCK_BYTES];
        for l in 0..PANEL {
            let r = p * PANEL + l;
            let (scale, corr) = if r < n {
                let src = &bytes[r * row_bytes + b * 34..r * row_bytes + (b + 1) * 34];
                let d = f16_to_f32((src[0] as u16) | ((src[1] as u16) << 8));
                let mut sum: i32 = 0;
                for i in 0..32 {
                    let q = src[2 + i];
                    sum += q as i8 as i32;
                    blk[128 + ((i / 4) * PANEL + l) * 4 + (i % 4)] = q;
                }
                (d, 128 * sum)
            } else {
                for i in 0..32 {
                    blk[128 + ((i / 4) * PANEL + l) * 4 + (i % 4)] = 0;
                }
                (0.0, 0)
            };
            blk[4 * l..4 * l + 4].copy_from_slice(&scale.to_le_bytes());
            blk[64 + 4 * l..64 + 4 * l + 4].copy_from_slice(&corr.to_le_bytes());
        }
    }
}

/// Rows `b * rows ..` of `x` (`[t][k]`) as a tile `[k][rows]`, zero past `t`.
pub fn pack_rows(x: &[f32], t: usize, k: usize, rows: usize, b: usize, out: &mut [f32]) {
    for j in 0..rows {
        let r = b * rows + j;
        if r < t {
            let row = &x[r * k..(r + 1) * k];
            for c in 0..k {
                out[c * rows + j] = row[c];
            }
        } else {
            for c in 0..k {
                out[c * rows + j] = 0.0;
            }
        }
    }
}

/// Rows `b * rows ..` of `x` (`[t][k]`) quantized as ggml's Q8_0 does it:
/// per row and block of 32, `d = max|x| / 127` (rounded to binary16) and
/// `q = round_ties_even(x * 127 / max|x|)`. Writes `q` (int8 bits) as `[k / 32][rows][32]` and
/// `d` as `[k / 32][rows]`; zero rows past `t`.
pub fn quantize_rows_q8(x: &[f32], t: usize, k: usize, rows: usize, b: usize, q: &mut [u8], d: &mut [f32]) {
    let nb = k / 32;
    for blk in 0..nb {
        for j in 0..rows {
            let r = b * rows + j;
            let qo = &mut q[(blk * rows + j) * 32..(blk * rows + j + 1) * 32];
            if r >= t {
                for v in qo.iter_mut() {
                    *v = 0;
                }
                d[blk * rows + j] = 0.0;
                continue;
            }
            let src = &x[r * k + blk * 32..r * k + blk * 32 + 32];
            let mut amax = 0.0f32;
            for &v in src {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            // ggml's x86 quantizer: d = amax / 127, scale by 127 / amax,
            // round half to even.
            let dd = amax / 127.0;
            let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
            for i in 0..32 {
                let v = (src[i] * id).round_ties_even() as i32;
                qo[i] = v.clamp(-127, 127) as i8 as u8;
            }
            d[blk * rows + j] = f16_to_f32(f32_to_f16(dd));
        }
    }
}

/// One row of `x` (`k` values, a multiple of 32) quantized to Q8_0.
pub fn quantize_row_q8(x: &[f32], q: &mut [u8], d: &mut [f32]) {
    let nb = x.len() / 32;
    for blk in 0..nb {
        let src = &x[blk * 32..blk * 32 + 32];
        let qo = &mut q[blk * 32..blk * 32 + 32];
        let mut amax = 0.0f32;
        for &v in src {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let dd = amax / 127.0;
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        for i in 0..32 {
            let v = (src[i] * id).round_ties_even() as i32;
            qo[i] = v.clamp(-127, 127) as i8 as u8;
        }
        d[blk] = f16_to_f32(f32_to_f16(dd));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_close() {
        let mut worst = 0.0f64;
        let mut x = -87.0f32;
        while x < 88.0 {
            let want = (x as f64).exp();
            let got = exp(x) as f64;
            let rel = ((got - want) / want).abs();
            if rel > worst {
                worst = rel;
            }
            x += 0.0137;
        }
        assert!(worst < 4e-7, "worst relative error {}", worst);
    }

    #[test]
    fn halves() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        for h in 0u16..=0xffff {
            let x = f16_to_f32(h);
            if !x.is_nan() {
                assert_eq!(f32_to_f16(x), h, "{:04x}", h);
            }
        }
    }

    #[test]
    fn tile_and_block_match_naive() {
        let (t, k) = (4usize, 40usize);
        let x: Vec<f32> = (0..t * k).map(|i| ((i * 7 % 13) as f32) * 0.1 - 0.6).collect();
        let w: Vec<f32> = (0..PANEL * k).map(|i| ((i * 5 % 11) as f32) * 0.125 - 0.5).collect();
        let mut xp = vec![0.0f32; k * 4];
        pack_rows(&x, t, k, 4, 0, &mut xp);
        let mut wp = vec![0.0f32; k * PANEL];
        pack_panel_f32(&w, PANEL, k, 0, &mut wp);
        let wh: Vec<u16> = wp.iter().map(|&v| f32_to_f16(v)).collect();
        let mut y1 = vec![0.0f32; 4 * PANEL];
        let mut y2 = vec![0.0f32; 4 * PANEL];
        block_f32_ref(&xp, &wp, &mut y1);
        tile_f16_ref(&xp, &wh, &mut y2);
        for i in 0..t {
            for j in 0..PANEL {
                let mut s = 0.0f32;
                for c in 0..k {
                    s += x[i * k + c] * w[j * k + c];
                }
                assert!((s - y1[i * PANEL + j]).abs() < 1e-4);
                assert!((s - y2[i * PANEL + j]).abs() < 1e-4);
            }
        }
    }
}
