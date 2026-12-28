//! The AVX2 + FMA + F16C kernel set (x86-64-v3 processors: Haswell, Zen 1
//! on). Sixteen 256-bit registers set the shapes: a 6x16 fused binary16 tile
//! (12 accumulators, two widened weight vectors, one broadcast), a 6x16 f32
//! block, a one-row matvec over four panels, and a 2x16 Q8 tile that uses
//! `vpmaddubsw` with the sign moved onto the weights.
//!
//! Safe wrappers check shapes and call `#[target_feature]` bodies; they are
//! reachable only through `crate::kernel_sets`, which checks the processor.

use std::arch::x86_64::*;
use voxasr_core::kernels::{KernelSet, PANEL, Q8_BLOCK_BYTES};
use voxasr_core::kquant::{Q4K_PANEL_BYTES, Q5K_PANEL_BYTES, Q6K_PANEL_BYTES, QK_K};
use voxasr_core::ops::Act;

pub(crate) static SET: KernelSet = KernelSet {
    name: "avx2",
    tile_rows: 6,
    tile_f16,
    block_rows: 6,
    block_panels: 1,
    block_f32,
    matvec4_f32,
    matvec4_f16,
    matvec4_q8w,
    tile_q8w,
    widen,
    q8_rows: 4,
    tile_q8,
    matvec4_q8,
    quantize_rows_q8,
    qk_rows: 4,
    tile_q4k,
    tile_q5k,
    tile_q6k,
    matvec4_q4k,
    matvec4_q5k,
    matvec4_q6k,
    quantize_rows_q8k,
    quantize_row_q8k: None,
    mha_row_fast: None,
    dot,
    axpy,
    epilogue,
    glu,
    bn_silu,
    exp_sum,
    mul_acc,
    layer_norm,
};

pub(crate) fn tile_q8_pub(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    tile_q8(xq, xd, w, y)
}

pub(crate) fn matvec4_q8_pub(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    matvec4_q8(xq, xd, w, y)
}

pub(crate) fn matvec4_q4k_pub(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    matvec4_q4k(xq, xd, xs, w, y)
}

pub(crate) fn matvec4_q5k_pub(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    matvec4_q5k(xq, xd, xs, w, y)
}

pub(crate) fn matvec4_q6k_pub(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    matvec4_q6k(xq, xd, xs, w, y)
}

fn tile_f16(x: &[f32], w: &[u16], y: &mut [f32]) {
    assert!(w.len() % PANEL == 0 && x.len() * 16 == w.len() * 6 && y.len() == 6 * PANEL, "tile_f16: shapes");
    unsafe { tile_f16_k(x.as_ptr(), w.as_ptr(), w.len() / PANEL, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile_f16_k(x: *const f32, w: *const u16, k: usize, y: *mut f32) {
    let mut a = [_mm256_setzero_ps(); 12];
    for j in 0..6 {
        a[2 * j] = _mm256_loadu_ps(y.add(16 * j));
        a[2 * j + 1] = _mm256_loadu_ps(y.add(16 * j + 8));
    }
    for c in 0..k {
        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(c * PANEL + 512) as *const i8);
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(c * PANEL) as *const __m128i));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(c * PANEL + 8) as *const __m128i));
        let xr = x.add(c * 6);
        for j in 0..6 {
            let s = _mm256_set1_ps(*xr.add(j));
            a[2 * j] = _mm256_fmadd_ps(s, w0, a[2 * j]);
            a[2 * j + 1] = _mm256_fmadd_ps(s, w1, a[2 * j + 1]);
        }
    }
    for j in 0..6 {
        _mm256_storeu_ps(y.add(16 * j), a[2 * j]);
        _mm256_storeu_ps(y.add(16 * j + 8), a[2 * j + 1]);
    }
}

fn block_f32(x: &[f32], w: &[f32], y: &mut [f32]) {
    assert!(w.len() % PANEL == 0 && x.len() * 16 == w.len() * 6 && y.len() == 6 * PANEL, "block_f32: shapes");
    unsafe { block_f32_k(x.as_ptr(), w.as_ptr(), w.len() / PANEL, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn block_f32_k(x: *const f32, w: *const f32, k: usize, y: *mut f32) {
    let mut a = [_mm256_setzero_ps(); 12];
    for j in 0..6 {
        a[2 * j] = _mm256_loadu_ps(y.add(16 * j));
        a[2 * j + 1] = _mm256_loadu_ps(y.add(16 * j + 8));
    }
    for c in 0..k {
        let w0 = _mm256_loadu_ps(w.add(c * PANEL));
        let w1 = _mm256_loadu_ps(w.add(c * PANEL + 8));
        let xr = x.add(c * 6);
        for j in 0..6 {
            let s = _mm256_set1_ps(*xr.add(j));
            a[2 * j] = _mm256_fmadd_ps(s, w0, a[2 * j]);
            a[2 * j + 1] = _mm256_fmadd_ps(s, w1, a[2 * j + 1]);
        }
    }
    for j in 0..6 {
        _mm256_storeu_ps(y.add(16 * j), a[2 * j]);
        _mm256_storeu_ps(y.add(16 * j + 8), a[2 * j + 1]);
    }
}

fn matvec4_f32(x: &[f32], w: &[f32], y: &mut [f32]) {
    assert!(w.len() == 4 * x.len() * PANEL && y.len() == 4 * PANEL, "matvec4: shapes");
    unsafe { matvec4_k(x.as_ptr(), w.as_ptr(), x.len(), y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matvec4_k(x: *const f32, w: *const f32, k: usize, y: *mut f32) {
    let mut a = [_mm256_setzero_ps(); 8];
    let ps = k * PANEL;
    for c in 0..k {
        let s = _mm256_set1_ps(*x.add(c));
        for p in 0..4 {
            a[2 * p] = _mm256_fmadd_ps(s, _mm256_loadu_ps(w.add(p * ps + c * PANEL)), a[2 * p]);
            a[2 * p + 1] = _mm256_fmadd_ps(s, _mm256_loadu_ps(w.add(p * ps + c * PANEL + 8)), a[2 * p + 1]);
        }
    }
    for p in 0..4 {
        _mm256_storeu_ps(y.add(p * PANEL), a[2 * p]);
        _mm256_storeu_ps(y.add(p * PANEL + 8), a[2 * p + 1]);
    }
}

fn matvec4_f16(x: &[f32], w: &[u16], y: &mut [f32]) {
    assert!(w.len() == 4 * x.len() * PANEL && y.len() == 4 * PANEL, "matvec4: shapes");
    unsafe { matvec4_f16_k(x.as_ptr(), w.as_ptr(), x.len(), y.as_mut_ptr()) }
}

/// `matvec4_k` with the weights widened in registers.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec4_f16_k(x: *const f32, w: *const u16, k: usize, y: *mut f32) {
    let mut a = [_mm256_setzero_ps(); 8];
    let ps = k * PANEL;
    for c in 0..k {
        let s = _mm256_set1_ps(*x.add(c));
        for p in 0..4 {
            let wp = w.add(p * ps + c * PANEL);
            a[2 * p] = _mm256_fmadd_ps(s, _mm256_cvtph_ps(_mm_loadu_si128(wp as *const __m128i)), a[2 * p]);
            a[2 * p + 1] = _mm256_fmadd_ps(s, _mm256_cvtph_ps(_mm_loadu_si128(wp.add(8) as *const __m128i)), a[2 * p + 1]);
        }
    }
    for p in 0..4 {
        _mm256_storeu_ps(y.add(p * PANEL), a[2 * p]);
        _mm256_storeu_ps(y.add(p * PANEL + 8), a[2 * p + 1]);
    }
}

fn matvec4_q8w(x: &[f32], q: &[i8], d: &[f32], y: &mut [f32]) {
    let k = x.len();
    assert!(k % 32 == 0 && q.len() == 4 * k * PANEL && d.len() == 4 * (k / 32) * PANEL && y.len() == 4 * PANEL, "matvec4_q8w: shapes");
    unsafe { matvec4_q8w_k(x.as_ptr(), q.as_ptr(), d.as_ptr(), k, y.as_mut_ptr()) }
}

/// Eight int8 weights times their scales: exact, as `to_f32` dequantizes.
#[inline(always)]
unsafe fn dequant8(q: *const i8, d: *const f32) -> __m256 {
    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q as *const __m128i))), _mm256_loadu_ps(d))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matvec4_q8w_k(x: *const f32, q: *const i8, d: *const f32, k: usize, y: *mut f32) {
    let mut a = [_mm256_setzero_ps(); 8];
    let (qs, ds) = (k * PANEL, (k / 32) * PANEL);
    for c in 0..k {
        let s = _mm256_set1_ps(*x.add(c));
        for p in 0..4 {
            let (qp, dp) = (q.add(p * qs + c * PANEL), d.add(p * ds + (c / 32) * PANEL));
            a[2 * p] = _mm256_fmadd_ps(s, dequant8(qp, dp), a[2 * p]);
            a[2 * p + 1] = _mm256_fmadd_ps(s, dequant8(qp.add(8), dp.add(8)), a[2 * p + 1]);
        }
    }
    for p in 0..4 {
        _mm256_storeu_ps(y.add(p * PANEL), a[2 * p]);
        _mm256_storeu_ps(y.add(p * PANEL + 8), a[2 * p + 1]);
    }
}

fn tile_q8w(x: &[f32], q: &[i8], d: &[f32], y: &mut [f32]) {
    let k = q.len() / PANEL;
    assert!(k % 32 == 0 && q.len() == k * PANEL && d.len() == (k / 32) * PANEL && x.len() == 6 * k && y.len() == 6 * PANEL, "tile_q8w: shapes");
    unsafe { tile_q8w_k(x.as_ptr(), q.as_ptr(), d.as_ptr(), k, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tile_q8w_k(x: *const f32, q: *const i8, d: *const f32, k: usize, y: *mut f32) {
    let mut a = [_mm256_setzero_ps(); 12];
    for j in 0..6 {
        a[2 * j] = _mm256_loadu_ps(y.add(16 * j));
        a[2 * j + 1] = _mm256_loadu_ps(y.add(16 * j + 8));
    }
    for c in 0..k {
        let (qp, dp) = (q.add(c * PANEL), d.add((c / 32) * PANEL));
        let w0 = dequant8(qp, dp);
        let w1 = dequant8(qp.add(8), dp.add(8));
        let xr = x.add(c * 6);
        for j in 0..6 {
            let s = _mm256_set1_ps(*xr.add(j));
            a[2 * j] = _mm256_fmadd_ps(s, w0, a[2 * j]);
            a[2 * j + 1] = _mm256_fmadd_ps(s, w1, a[2 * j + 1]);
        }
    }
    for j in 0..6 {
        _mm256_storeu_ps(y.add(16 * j), a[2 * j]);
        _mm256_storeu_ps(y.add(16 * j + 8), a[2 * j + 1]);
    }
}

fn widen(src: &[u16], dst: &mut [f32]) {
    assert!(src.len() == dst.len(), "widen: lengths differ");
    let n = src.len() / 8 * 8;
    unsafe { widen_k(src.as_ptr(), dst.as_mut_ptr(), n) };
    for i in n..src.len() {
        dst[i] = voxasr_core::kernels::f16_to_f32(src[i]);
    }
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn widen_k(src: *const u16, dst: *mut f32, n: usize) {
    let mut i = 0;
    while i < n {
        _mm256_storeu_ps(dst.add(i), _mm256_cvtph_ps(_mm_loadu_si128(src.add(i) as *const __m128i)));
        i += 8;
    }
}

fn tile_q8(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % Q8_BLOCK_BYTES == 0, "tile_q8: shapes");
    let nb = w.len() / Q8_BLOCK_BYTES;
    assert!(xq.len() == nb * 4 * 32 && xd.len() == nb * 4 && y.len() == 4 * PANEL, "tile_q8: shapes");
    unsafe { tile_q8_k::<4>(xq.as_ptr(), xd.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// Process one 8-column half (`h = 0` then `h = 1`) per block so all 4 rows'
/// integer accumulators stay in YMM registers alongside weight/x temps.
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_q8_k<const R: usize>(xq: *const u8, xd: *const f32, w: *const u8, nb: usize, y: *mut f32) {
    let ones = _mm256_set1_epi16(1);
    for b in 0..nb {
        let blk = w.add(b * Q8_BLOCK_BYTES);
        let x_b = xq.add(b * R * 32);
        for h in 0..2 {
            let mut acc = [_mm256_setzero_si256(); R];
            for g in 0..8 {
                let wv = _mm256_loadu_si256(blk.add(128 + g * 64 + 32 * h) as *const __m256i);
                let x_g = x_b.add(g * 4);
                for j in 0..R {
                    let xb = _mm256_set1_epi32(std::ptr::read_unaligned(x_g.add(j * 32) as *const i32));
                    let aw = _mm256_sign_epi8(wv, wv);
                    let sx = _mm256_sign_epi8(xb, wv);
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                    acc[j] = _mm256_add_epi32(acc[j], p);
                }
            }
            let sc = _mm256_loadu_ps((blk as *const f32).add(8 * h));
            for j in 0..R {
                let d = _mm256_set1_ps(*xd.add(b * R + j));
                let yp = y.add(16 * j + 8 * h);
                _mm256_storeu_ps(yp, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[j]), _mm256_mul_ps(sc, d), _mm256_loadu_ps(yp)));
            }
        }
    }
}

fn matvec4_q8(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q8_BLOCK_BYTES) == 0, "matvec4_q8: shapes");
    let nb = w.len() / (4 * Q8_BLOCK_BYTES);
    assert!(xq.len() == nb * 32 && xd.len() == nb && y.len() == 4 * PANEL, "matvec4_q8: shapes");
    unsafe { matvec4_q8_k(xq.as_ptr(), xd.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matvec4_q8_k(xq: *const u8, xd: *const f32, w: *const u8, nb: usize, y: *mut f32) {
    let plen = nb * Q8_BLOCK_BYTES;
    let ones = _mm256_set1_epi16(1);
    let mut accf = [_mm256_setzero_ps(); 8];
    for b in 0..nb {
        let blks = [
            w.add(b * Q8_BLOCK_BYTES),
            w.add(plen + b * Q8_BLOCK_BYTES),
            w.add(2 * plen + b * Q8_BLOCK_BYTES),
            w.add(3 * plen + b * Q8_BLOCK_BYTES),
        ];
        let x_b = xq.add(b * 32);
        let xdb = _mm256_set1_ps(*xd.add(b));
        for h in 0..2 {
            let mut acc = [_mm256_setzero_si256(); 4];
            for g in 0..8 {
                let xb = _mm256_set1_epi32(std::ptr::read_unaligned(x_b.add(g * 4) as *const i32));
                let off = 128 + g * 64 + 32 * h;
                for p in 0..4 {
                    let wv = _mm256_loadu_si256(blks[p].add(off) as *const __m256i);
                    let aw = _mm256_sign_epi8(wv, wv);
                    let sx = _mm256_sign_epi8(xb, wv);
                    let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                    acc[p] = _mm256_add_epi32(acc[p], prod);
                }
            }
            for p in 0..4 {
                let sc = _mm256_loadu_ps((blks[p] as *const f32).add(8 * h));
                accf[2 * p + h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[p]), _mm256_mul_ps(sc, xdb), accf[2 * p + h]);
            }
        }
    }
    for p in 0..4 {
        _mm256_storeu_ps(y.add(16 * p), accf[2 * p]);
        _mm256_storeu_ps(y.add(16 * p + 8), accf[2 * p + 1]);
    }
}

#[inline(always)]
unsafe fn hmax8(v: __m256) -> f32 {
    let m = _mm_max_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let m = _mm_max_ss(m, _mm_movehdup_ps(m));
    _mm_cvtss_f32(m)
}

fn quantize_rows_q8(x: &[f32], t: usize, k: usize, rows: usize, b: usize, q: &mut [u8], d: &mut [f32]) {
    assert!(k % 32 == 0, "quantize_rows_q8: k");
    let nb = k / 32;
    assert!(x.len() >= t * k && q.len() >= nb * rows * 32 && d.len() >= nb * rows, "quantize_rows_q8: shapes");
    unsafe { quantize_rows_q8_k(x.as_ptr(), t, k, rows, b, q.as_mut_ptr(), d.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn quantize_rows_q8_k(x: *const f32, t: usize, k: usize, rows: usize, b: usize, q: *mut u8, d: *mut f32) {
    let nb = k / 32;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
    let v127 = _mm256_set1_epi32(127);
    let vn127 = _mm256_set1_epi32(-127);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let z256 = _mm256_setzero_si256();
    for j in 0..rows {
        let r = b * rows + j;
        if r >= t {
            for blk in 0..nb {
                let at = blk * rows + j;
                _mm256_storeu_si256(q.add(at * 32) as *mut __m256i, z256);
                *d.add(at) = 0.0;
            }
            continue;
        }
        let row = x.add(r * k);
        for blk in 0..nb {
            let src = row.add(blk * 32);
            let at = blk * rows + j;
            let v0 = _mm256_loadu_ps(src);
            let v1 = _mm256_loadu_ps(src.add(8));
            let v2 = _mm256_loadu_ps(src.add(16));
            let v3 = _mm256_loadu_ps(src.add(24));
            let m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
            let m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
            let amax = hmax8(_mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_setzero_ps()));
            let dd = amax / 127.0;
            let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
            let vid = _mm256_set1_ps(id);
            let i0 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vid)), v127), vn127);
            let i1 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vid)), v127), vn127);
            let i2 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vid)), v127), vn127);
            let i3 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vid)), v127), vn127);
            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
            _mm256_storeu_si256(q.add(at * 32) as *mut __m256i, packed);
            let h = _mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_set_ss(dd));
            *d.add(at) = _mm_cvtss_f32(_mm_cvtph_ps(h));
        }
    }
}

fn quantize_rows_q8k(x: &[f32], t: usize, k: usize, rows: usize, b: usize, q: &mut [u8], d: &mut [f32], s: &mut [i32]) {
    assert!(k % QK_K == 0, "quantize_rows_q8k: k");
    let nb = k / QK_K;
    assert!(x.len() >= t * k && q.len() >= nb * rows * QK_K && d.len() >= nb * rows && s.len() >= nb * rows * 16, "quantize_rows_q8k: shapes");
    unsafe { quantize_rows_q8k_k(x.as_ptr(), t, k, rows, b, q.as_mut_ptr(), d.as_mut_ptr(), s.as_mut_ptr()) }
}

#[target_feature(enable = "avx2")]
unsafe fn quantize_rows_q8k_k(x: *const f32, t: usize, k: usize, rows: usize, b: usize, q: *mut u8, d: *mut f32, s: *mut i32) {
    let nb = k / QK_K;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
    let v127 = _mm256_set1_epi32(127);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let z256 = _mm256_setzero_si256();
    for j in 0..rows {
        let r = b * rows + j;
        if r >= t {
            for blk in 0..nb {
                let at = blk * rows + j;
                let qo = q.add(at * QK_K);
                for c in 0..8 {
                    _mm256_storeu_si256(qo.add(c * 32) as *mut __m256i, z256);
                }
                _mm256_storeu_si256(s.add(at * 16) as *mut __m256i, z256);
                _mm256_storeu_si256(s.add(at * 16 + 8) as *mut __m256i, z256);
                *d.add(at) = 0.0;
            }
            continue;
        }
        let row = x.add(r * k);
        for blk in 0..nb {
            let src = row.add(blk * QK_K);
            let at = blk * rows + j;
            let qo = q.add(at * QK_K);
            let so = s.add(at * 16);
            let mut m0 = _mm256_setzero_ps();
            let mut m1 = _mm256_setzero_ps();
            let mut m2 = _mm256_setzero_ps();
            let mut m3 = _mm256_setzero_ps();
            let mut i = 0;
            while i < QK_K {
                m0 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src.add(i)), abs_mask), m0);
                m1 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src.add(i + 8)), abs_mask), m1);
                m2 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src.add(i + 16)), abs_mask), m2);
                m3 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src.add(i + 24)), abs_mask), m3);
                i += 32;
            }
            let amax = hmax8(_mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3)));
            if amax == 0.0 {
                for c in 0..8 {
                    _mm256_storeu_si256(qo.add(c * 32) as *mut __m256i, z256);
                }
                _mm256_storeu_si256(so as *mut __m256i, z256);
                _mm256_storeu_si256(so.add(8) as *mut __m256i, z256);
                *d.add(at) = 0.0;
                continue;
            }
            let v_amax = _mm256_set1_ps(amax);
            let mut max = amax;
            i = 0;
            while i < QK_K {
                let av = _mm256_and_ps(_mm256_loadu_ps(src.add(i)), abs_mask);
                let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(av, v_amax));
                if mask != 0 {
                    max = *src.add(i + mask.trailing_zeros() as usize);
                    break;
                }
                i += 8;
            }
            let iscale = -127.0f32 / max;
            *d.add(at) = 1.0 / iscale;
            let v_iscale = _mm256_set1_ps(iscale);
            for g4 in 0..4 {
                let base = g4 * 64;
                let pack32 = |off: usize| -> __m256i {
                    let i0 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.add(off)), v_iscale)), v127);
                    let i1 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.add(off + 8)), v_iscale)), v127);
                    let i2 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.add(off + 16)), v_iscale)), v127);
                    let i3 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.add(off + 24)), v_iscale)), v127);
                    let p01 = _mm256_packs_epi32(i0, i1);
                    let p23 = _mm256_packs_epi32(i2, i3);
                    _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm)
                };
                let q01 = pack32(base);
                let q23 = pack32(base + 32);
                _mm256_storeu_si256(qo.add(base) as *mut __m256i, q01);
                _mm256_storeu_si256(qo.add(base + 32) as *mut __m256i, q23);
                let p01 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, q01), ones_i16);
                let p23 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, q23), ones_i16);
                let h1 = _mm256_hadd_epi32(p01, p23);
                let h2 = _mm256_hadd_epi32(h1, h1);
                let sums = _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256::<1>(h2));
                _mm_storeu_si128(so.add(g4 * 4) as *mut __m128i, sums);
            }
        }
    }
}

pub(crate) fn tile_q4k_pub(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    tile_q4k(xq, xd, xs, w, y)
}

pub(crate) fn tile_q5k_pub(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    tile_q5k(xq, xd, xs, w, y)
}

pub(crate) fn tile_q6k_pub(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    tile_q6k(xq, xd, xs, w, y)
}

fn qk_shapes(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &[f32], panel: usize, rows: usize) -> usize {
    assert!(w.len() % panel == 0, "tile_qk: shapes");
    let nb = w.len() / panel;
    assert!(xq.len() == nb * rows * QK_K && xd.len() == nb * rows && xs.len() == nb * rows * 16 && y.len() == rows * PANEL, "tile_qk: shapes");
    nb
}

fn tile_q4k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q4K_PANEL_BYTES, 4);
    unsafe { tile_q4k_k::<4>(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// Four unsigned weight bytes times four signed activation bytes, summed per
/// 32-bit lane (`vpmaddubsw` pairs fit i16: at most 2 * 63 * 127).
#[inline(always)]
unsafe fn dot4(w: __m256i, x: __m256i, ones: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones)
}

/// See `kquant::tile_q4k_rows`. Processes one 8-column half (`h = 0` then
/// `h = 1`) per super-block so all 4 rows' `isum` and `dot` accumulators stay
/// in the 16 YMM registers without spills.
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_q4k_k<const R: usize>(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let m4 = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let sign = _mm256_set1_ps(-0.0);
    for b in 0..nb {
        let blk = w.add(b * Q4K_PANEL_BYTES);
        let x_b = xq.add(b * R * QK_K);
        for h in 0..2 {
            let mut isum = [_mm256_setzero_si256(); R];
            for j in 0..8 {
                let mut dot = [_mm256_setzero_si256(); R];
                let w_j = blk.add(384 + j * 4 * 64 + 32 * h);
                let x_j = x_b.add(32 * j);
                for v in 0..4 {
                    let wv = _mm256_loadu_si256(w_j.add(v * 64) as *const __m256i);
                    let lo = _mm256_and_si256(wv, m4);
                    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(wv), m4);
                    let xv = x_j.add(4 * v);
                    for r in 0..R {
                        let xl = _mm256_set1_epi32(std::ptr::read_unaligned(xv.add(r * QK_K) as *const i32));
                        let xh = _mm256_set1_epi32(std::ptr::read_unaligned(xv.add(r * QK_K + 16) as *const i32));
                        dot[r] = _mm256_add_epi32(dot[r], _mm256_add_epi32(dot4(lo, xl, ones), dot4(hi, xh, ones)));
                    }
                }
                let sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.add(128 + j * 16 + 8 * h) as *const __m128i));
                for r in 0..R {
                    isum[r] = _mm256_add_epi32(isum[r], _mm256_mullo_epi32(dot[r], sc));
                }
            }
            let mut msum = [_mm256_setzero_si256(); R];
            for j in 0..8 {
                let mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.add(256 + j * 16 + 8 * h) as *const __m128i));
                for r in 0..R {
                    let s = xs.add((b * R + r) * 16 + 2 * j);
                    msum[r] = _mm256_add_epi32(msum[r], _mm256_mullo_epi32(mn, _mm256_set1_epi32(*s + *s.add(1))));
                }
            }
            let dv = _mm256_loadu_ps((blk as *const f32).add(8 * h));
            let mv = _mm256_loadu_ps((blk.add(64) as *const f32).add(8 * h));
            for r in 0..R {
                let xdr = _mm256_set1_ps(*xd.add(b * R + r));
                let dl = _mm256_mul_ps(dv, xdr);
                let ml = _mm256_xor_ps(_mm256_mul_ps(mv, xdr), sign);
                let yp = y.add(16 * r + 8 * h);
                let mut acc = _mm256_loadu_ps(yp);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum[r]), dl, acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(msum[r]), ml, acc);
                _mm256_storeu_ps(yp, acc);
            }
        }
    }
}

fn tile_q5k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q5K_PANEL_BYTES, 4);
    unsafe { tile_q5k_k::<4>(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// See `kquant::tile_q5k_rows`. Processes one 8-column half per super-block
/// so all 4 rows' `isum` and `dot` accumulators fit in YMM registers.
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_q5k_k<const R: usize>(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let ones = _mm256_set1_epi16(1);
    let sign = _mm256_set1_ps(-0.0);
    for b in 0..nb {
        let blk = w.add(b * Q5K_PANEL_BYTES);
        let x_b = xq.add(b * R * QK_K);
        for h in 0..2 {
            let mut isum = [_mm256_setzero_si256(); R];
            for j in 0..8 {
                let mut dot = [_mm256_setzero_si256(); R];
                let w_j = blk.add(384 + j * 8 * 64 + 32 * h);
                let x_j = x_b.add(32 * j);
                for v in 0..8 {
                    let wv = _mm256_loadu_si256(w_j.add(v * 64) as *const __m256i);
                    let xv = x_j.add(4 * v);
                    for r in 0..R {
                        let xr = _mm256_set1_epi32(std::ptr::read_unaligned(xv.add(r * QK_K) as *const i32));
                        dot[r] = _mm256_add_epi32(dot[r], dot4(wv, xr, ones));
                    }
                }
                let sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.add(128 + j * 16 + 8 * h) as *const __m128i));
                for r in 0..R {
                    isum[r] = _mm256_add_epi32(isum[r], _mm256_mullo_epi32(dot[r], sc));
                }
            }
            let mut msum = [_mm256_setzero_si256(); R];
            for j in 0..8 {
                let mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.add(256 + j * 16 + 8 * h) as *const __m128i));
                for r in 0..R {
                    let s = xs.add((b * R + r) * 16 + 2 * j);
                    msum[r] = _mm256_add_epi32(msum[r], _mm256_mullo_epi32(mn, _mm256_set1_epi32(*s + *s.add(1))));
                }
            }
            let dv = _mm256_loadu_ps((blk as *const f32).add(8 * h));
            let mv = _mm256_loadu_ps((blk.add(64) as *const f32).add(8 * h));
            for r in 0..R {
                let xdr = _mm256_set1_ps(*xd.add(b * R + r));
                let dl = _mm256_mul_ps(dv, xdr);
                let ml = _mm256_xor_ps(_mm256_mul_ps(mv, xdr), sign);
                let yp = y.add(16 * r + 8 * h);
                let mut acc = _mm256_loadu_ps(yp);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum[r]), dl, acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(msum[r]), ml, acc);
                _mm256_storeu_ps(yp, acc);
            }
        }
    }
}

fn matvec4_q5k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q5K_PANEL_BYTES) == 0, "matvec4_q5k: shapes");
    let nb = w.len() / (4 * Q5K_PANEL_BYTES);
    assert!(xq.len() == nb * QK_K && xd.len() == nb && xs.len() == nb * 16 && y.len() == 4 * PANEL, "matvec4_q5k: shapes");
    unsafe { matvec4_q5k_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matvec4_q5k_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let plen = nb * Q5K_PANEL_BYTES;
    let ones = _mm256_set1_epi16(1);
    let sign = _mm256_set1_ps(-0.0);
    let mut accf = [_mm256_setzero_ps(); 8];
    for b in 0..nb {
        let blks = [
            w.add(b * Q5K_PANEL_BYTES),
            w.add(plen + b * Q5K_PANEL_BYTES),
            w.add(2 * plen + b * Q5K_PANEL_BYTES),
            w.add(3 * plen + b * Q5K_PANEL_BYTES),
        ];
        let x_b = xq.add(b * QK_K);
        let s = xs.add(b * 16);
        let xdb = _mm256_set1_ps(*xd.add(b));
        for h in 0..2 {
            let mut isum = [_mm256_setzero_si256(); 4];
            for j in 0..8 {
                let mut dot = [_mm256_setzero_si256(); 4];
                let x_j = x_b.add(32 * j);
                for v in 0..8 {
                    let xv = _mm256_set1_epi32(std::ptr::read_unaligned(x_j.add(4 * v) as *const i32));
                    let off = 384 + (j * 8 + v) * 64 + 32 * h;
                    for p in 0..4 {
                        let wv = _mm256_loadu_si256(blks[p].add(off) as *const __m256i);
                        dot[p] = _mm256_add_epi32(dot[p], dot4(wv, xv, ones));
                    }
                }
                for p in 0..4 {
                    let sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blks[p].add(128 + j * 16 + 8 * h) as *const __m128i));
                    isum[p] = _mm256_add_epi32(isum[p], _mm256_mullo_epi32(dot[p], sc));
                }
            }
            let mut msum = [_mm256_setzero_si256(); 4];
            for j in 0..8 {
                let s32 = _mm256_set1_epi32(*s.add(2 * j) + *s.add(2 * j + 1));
                for p in 0..4 {
                    let mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blks[p].add(256 + j * 16 + 8 * h) as *const __m128i));
                    msum[p] = _mm256_add_epi32(msum[p], _mm256_mullo_epi32(mn, s32));
                }
            }
            for p in 0..4 {
                let dl = _mm256_mul_ps(_mm256_loadu_ps((blks[p] as *const f32).add(8 * h)), xdb);
                let ml = _mm256_xor_ps(_mm256_mul_ps(_mm256_loadu_ps((blks[p].add(64) as *const f32).add(8 * h)), xdb), sign);
                let idx = 2 * p + h;
                accf[idx] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum[p]), dl, accf[idx]);
                accf[idx] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(msum[p]), ml, accf[idx]);
            }
        }
    }
    for p in 0..4 {
        _mm256_storeu_ps(y.add(16 * p), accf[2 * p]);
        _mm256_storeu_ps(y.add(16 * p + 8), accf[2 * p + 1]);
    }
}

fn matvec4_q4k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q4K_PANEL_BYTES) == 0, "matvec4_q4k: shapes");
    let nb = w.len() / (4 * Q4K_PANEL_BYTES);
    assert!(xq.len() == nb * QK_K && xd.len() == nb && xs.len() == nb * 16 && y.len() == 4 * PANEL, "matvec4_q4k: shapes");
    unsafe { matvec4_q4k_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matvec4_q4k_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let plen = nb * Q4K_PANEL_BYTES;
    let m4 = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let sign = _mm256_set1_ps(-0.0);
    let mut accf = [_mm256_setzero_ps(); 8];
    for b in 0..nb {
        let blks = [
            w.add(b * Q4K_PANEL_BYTES),
            w.add(plen + b * Q4K_PANEL_BYTES),
            w.add(2 * plen + b * Q4K_PANEL_BYTES),
            w.add(3 * plen + b * Q4K_PANEL_BYTES),
        ];
        let x_b = xq.add(b * QK_K);
        let s = xs.add(b * 16);
        let xdb = _mm256_set1_ps(*xd.add(b));
        for h in 0..2 {
            let mut isum = [_mm256_setzero_si256(); 4];
            for j in 0..8 {
                let mut dot = [_mm256_setzero_si256(); 4];
                let x_j = x_b.add(32 * j);
                for v in 0..4 {
                    let xl = _mm256_set1_epi32(std::ptr::read_unaligned(x_j.add(4 * v) as *const i32));
                    let xh = _mm256_set1_epi32(std::ptr::read_unaligned(x_j.add(16 + 4 * v) as *const i32));
                    let off = 384 + (j * 4 + v) * 64 + 32 * h;
                    for p in 0..4 {
                        let wv = _mm256_loadu_si256(blks[p].add(off) as *const __m256i);
                        let lo = _mm256_and_si256(wv, m4);
                        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(wv), m4);
                        dot[p] = _mm256_add_epi32(dot[p], _mm256_add_epi32(dot4(lo, xl, ones), dot4(hi, xh, ones)));
                    }
                }
                for p in 0..4 {
                    let sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blks[p].add(128 + j * 16 + 8 * h) as *const __m128i));
                    isum[p] = _mm256_add_epi32(isum[p], _mm256_mullo_epi32(dot[p], sc));
                }
            }
            let mut msum = [_mm256_setzero_si256(); 4];
            for j in 0..8 {
                let s32 = _mm256_set1_epi32(*s.add(2 * j) + *s.add(2 * j + 1));
                for p in 0..4 {
                    let mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blks[p].add(256 + j * 16 + 8 * h) as *const __m128i));
                    msum[p] = _mm256_add_epi32(msum[p], _mm256_mullo_epi32(mn, s32));
                }
            }
            for p in 0..4 {
                let dl = _mm256_mul_ps(_mm256_loadu_ps((blks[p] as *const f32).add(8 * h)), xdb);
                let ml = _mm256_xor_ps(_mm256_mul_ps(_mm256_loadu_ps((blks[p].add(64) as *const f32).add(8 * h)), xdb), sign);
                let idx = 2 * p + h;
                accf[idx] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum[p]), dl, accf[idx]);
                accf[idx] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(msum[p]), ml, accf[idx]);
            }
        }
    }
    for p in 0..4 {
        _mm256_storeu_ps(y.add(16 * p), accf[2 * p]);
        _mm256_storeu_ps(y.add(16 * p + 8), accf[2 * p + 1]);
    }
}

fn tile_q6k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q6K_PANEL_BYTES, 4);
    unsafe { tile_q6k_k::<4>(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// See `kquant::tile_q6k_rows`. Processes one 8-column half per super-block
/// so all 4 rows' accumulators fit in YMM registers.
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_q6k_k<const R: usize>(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let ones = _mm256_set1_epi16(1);
    for b in 0..nb {
        let blk = w.add(b * Q6K_PANEL_BYTES);
        let x_b = xq.add(b * R * QK_K);
        for h in 0..2 {
            let mut isum = [_mm256_setzero_si256(); R];
            for j in 0..16 {
                let mut dot = [_mm256_setzero_si256(); R];
                let w_j = blk.add(320 + j * 4 * 64 + 32 * h);
                let x_j = x_b.add(16 * j);
                for v in 0..4 {
                    let wv = _mm256_loadu_si256(w_j.add(v * 64) as *const __m256i);
                    let xv = x_j.add(4 * v);
                    for r in 0..R {
                        let xr = _mm256_set1_epi32(std::ptr::read_unaligned(xv.add(r * QK_K) as *const i32));
                        dot[r] = _mm256_add_epi32(dot[r], dot4(wv, xr, ones));
                    }
                }
                let sc = _mm256_cvtepi8_epi32(_mm_loadl_epi64(blk.add(64 + j * 16 + 8 * h) as *const __m128i));
                for r in 0..R {
                    let off = _mm256_set1_epi32(32 * *xs.add((b * R + r) * 16 + j));
                    isum[r] = _mm256_add_epi32(isum[r], _mm256_mullo_epi32(_mm256_sub_epi32(dot[r], off), sc));
                }
            }
            let dv = _mm256_loadu_ps((blk as *const f32).add(8 * h));
            for r in 0..R {
                let dl = _mm256_mul_ps(dv, _mm256_set1_ps(*xd.add(b * R + r)));
                let yp = y.add(16 * r + 8 * h);
                _mm256_storeu_ps(yp, _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum[r]), dl, _mm256_loadu_ps(yp)));
            }
        }
    }
}

fn matvec4_q6k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q6K_PANEL_BYTES) == 0, "matvec4_q6k: shapes");
    let nb = w.len() / (4 * Q6K_PANEL_BYTES);
    assert!(xq.len() == nb * QK_K && xd.len() == nb && xs.len() == nb * 16 && y.len() == 4 * PANEL, "matvec4_q6k: shapes");
    unsafe { matvec4_q6k_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matvec4_q6k_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let plen = nb * Q6K_PANEL_BYTES;
    let ones = _mm256_set1_epi16(1);
    let mut accf = [_mm256_setzero_ps(); 8];
    for b in 0..nb {
        let blks = [
            w.add(b * Q6K_PANEL_BYTES),
            w.add(plen + b * Q6K_PANEL_BYTES),
            w.add(2 * plen + b * Q6K_PANEL_BYTES),
            w.add(3 * plen + b * Q6K_PANEL_BYTES),
        ];
        let x_b = xq.add(b * QK_K);
        let xdb = _mm256_set1_ps(*xd.add(b));
        for h in 0..2 {
            let mut isum = [_mm256_setzero_si256(); 4];
            for j in 0..16 {
                let mut dot = [_mm256_setzero_si256(); 4];
                let x_j = x_b.add(16 * j);
                for v in 0..4 {
                    let xv = _mm256_set1_epi32(std::ptr::read_unaligned(x_j.add(4 * v) as *const i32));
                    let off = 320 + (j * 4 + v) * 64 + 32 * h;
                    for p in 0..4 {
                        let wv = _mm256_loadu_si256(blks[p].add(off) as *const __m256i);
                        dot[p] = _mm256_add_epi32(dot[p], dot4(wv, xv, ones));
                    }
                }
                let off = _mm256_set1_epi32(32 * *xs.add(b * 16 + j));
                for p in 0..4 {
                    let sc = _mm256_cvtepi8_epi32(_mm_loadl_epi64(blks[p].add(64 + j * 16 + 8 * h) as *const __m128i));
                    isum[p] = _mm256_add_epi32(isum[p], _mm256_mullo_epi32(_mm256_sub_epi32(dot[p], off), sc));
                }
            }
            for p in 0..4 {
                let dl = _mm256_mul_ps(_mm256_loadu_ps((blks[p] as *const f32).add(8 * h)), xdb);
                let idx = 2 * p + h;
                accf[idx] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum[p]), dl, accf[idx]);
            }
        }
    }
    for p in 0..4 {
        _mm256_storeu_ps(y.add(16 * p), accf[2 * p]);
        _mm256_storeu_ps(y.add(16 * p + 8), accf[2 * p + 1]);
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    unsafe { dot_k(a.as_ptr(), b.as_ptr(), n) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_k(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)), s1);
        i += 16;
    }
    if i + 8 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), s0);
        i += 8;
    }
    let v = _mm256_add_ps(s0, s1);
    let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    let h = _mm_add_ss(h, _mm_shuffle_ps::<1>(h, h));
    let mut s = _mm_cvtss_f32(h);
    while i < n {
        s += *a.add(i) * *b.add(i);
        i += 1;
    }
    s
}

fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    unsafe { axpy_k(a, x.as_ptr(), y.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_k(a: f32, x: *const f32, y: *mut f32, n: usize) {
    let av = _mm256_set1_ps(a);
    let mut i = 0;
    while i + 8 <= n {
        _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(av, _mm256_loadu_ps(x.add(i)), _mm256_loadu_ps(y.add(i))));
        i += 8;
    }
    while i < n {
        *y.add(i) = a.mul_add(*x.add(i), *y.add(i));
        i += 1;
    }
}

// ------------------------------------------------------- element-wise, exact

/// The scalar `kernels::exp`, lane by lane, with the same operations in the
/// same order (no fusing), so it agrees with it to the bit.
#[inline(always)]
unsafe fn exp8(x: __m256) -> __m256 {
    let c = |v: f32| _mm256_set1_ps(v);
    // min/max return their second operand on a NaN: x goes second.
    let x = _mm256_max_ps(c(-87.0), _mm256_min_ps(c(88.0), x));
    let t = _mm256_add_ps(_mm256_mul_ps(x, c(1.442_695)), c(12_582_912.0));
    let n = _mm256_sub_ps(t, c(12_582_912.0));
    let r = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(n, c(0.693_145_75))), _mm256_mul_ps(n, c(1.428_606_8e-6)));
    let mut p = _mm256_add_ps(c(0.008_333_334), _mm256_mul_ps(r, c(0.001_388_888_9)));
    p = _mm256_add_ps(c(0.041_666_668), _mm256_mul_ps(r, p));
    p = _mm256_add_ps(c(0.166_666_67), _mm256_mul_ps(r, p));
    p = _mm256_add_ps(c(0.5), _mm256_mul_ps(r, p));
    p = _mm256_add_ps(c(1.0), _mm256_mul_ps(r, p));
    p = _mm256_add_ps(c(1.0), _mm256_mul_ps(r, p));
    let bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127)));
    _mm256_mul_ps(p, _mm256_castsi256_ps(bits))
}

#[inline(always)]
unsafe fn silu8(x: __m256) -> __m256 {
    _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0), exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))))
}

#[inline(always)]
unsafe fn sigmoid8(x: __m256) -> __m256 {
    _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_add_ps(_mm256_set1_ps(1.0), exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))))
}

#[inline(always)]
unsafe fn gelu8(x: __m256) -> __m256 {
    use voxasr_core::kernels::{GELU_A, GELU_C2};
    let c = |v: f32| _mm256_set1_ps(v);
    let t = _mm256_mul_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(x, x), c(GELU_A)), c(1.0)), x), c(GELU_C2));
    _mm256_div_ps(x, _mm256_add_ps(c(1.0), exp8(_mm256_sub_ps(_mm256_setzero_ps(), t))))
}

fn epilogue(src: &[f32], bias: Option<&[f32]>, act: Act, accumulate: f32, dst: &mut [f32]) {
    let n = dst.len();
    assert!(src.len() >= n && bias.map(|b| b.len() >= n).unwrap_or(true), "epilogue: shapes");
    let a = match act {
        Act::None => 0,
        Act::Relu => 1,
        Act::Silu => 2,
        Act::Sigmoid => 3,
        Act::Gelu => 4,
    };
    let n8 = n / 8 * 8;
    unsafe { epilogue_k(src.as_ptr(), bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()), a, accumulate, dst.as_mut_ptr(), n8) };
    for i in n8..n {
        let mut v = src[i];
        if let Some(b) = bias {
            v += b[i];
        }
        v = voxasr_core::kernels::act_ref(v, act);
        if accumulate != 0.0 {
            dst[i] += accumulate * v;
        } else {
            dst[i] = v;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn epilogue_k(src: *const f32, bias: *const f32, act: u32, accumulate: f32, dst: *mut f32, n: usize) {
    let acc = _mm256_set1_ps(accumulate);
    let mut i = 0;
    while i < n {
        let mut v = _mm256_loadu_ps(src.add(i));
        if !bias.is_null() {
            v = _mm256_add_ps(v, _mm256_loadu_ps(bias.add(i)));
        }
        v = match act {
            1 => _mm256_max_ps(v, _mm256_setzero_ps()),
            2 => silu8(v),
            3 => sigmoid8(v),
            4 => gelu8(v),
            _ => v,
        };
        if accumulate != 0.0 {
            v = _mm256_add_ps(_mm256_loadu_ps(dst.add(i)), _mm256_mul_ps(acc, v));
        }
        _mm256_storeu_ps(dst.add(i), v);
        i += 8;
    }
}

fn glu(a: &[f32], g: &[f32], out: &mut [f32]) {
    let n = out.len();
    assert!(a.len() >= n && g.len() >= n, "glu: shapes");
    let n8 = n / 8 * 8;
    unsafe { glu_k(a.as_ptr(), g.as_ptr(), out.as_mut_ptr(), n8) };
    for i in n8..n {
        out[i] = a[i] * voxasr_core::kernels::sigmoid(g[i]);
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn glu_k(a: *const f32, g: *const f32, out: *mut f32, n: usize) {
    let mut i = 0;
    while i < n {
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(_mm256_loadu_ps(a.add(i)), sigmoid8(_mm256_loadu_ps(g.add(i)))));
        i += 8;
    }
}

fn bn_silu(y: &mut [f32], scale: &[f32], shift: &[f32]) {
    let n = y.len();
    assert!(scale.len() >= n && shift.len() >= n, "bn_silu: shapes");
    let n8 = n / 8 * 8;
    unsafe { bn_silu_k(y.as_mut_ptr(), scale.as_ptr(), shift.as_ptr(), n8) };
    for i in n8..n {
        y[i] = voxasr_core::kernels::silu(y[i] * scale[i] + shift[i]);
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn bn_silu_k(y: *mut f32, scale: *const f32, shift: *const f32, n: usize) {
    let mut i = 0;
    while i < n {
        let v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(y.add(i)), _mm256_loadu_ps(scale.add(i))), _mm256_loadu_ps(shift.add(i)));
        _mm256_storeu_ps(y.add(i), silu8(v));
        i += 8;
    }
}

fn exp_sum(x: &mut [f32], m: f32) -> f32 {
    let n = x.len();
    let n8 = n / 8 * 8;
    let mut s = unsafe { exp_sum_k(x.as_mut_ptr(), n8, m) };
    for v in x[n8..].iter_mut() {
        let e = voxasr_core::kernels::exp(*v - m);
        *v = e;
        s += e;
    }
    s
}

#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sum_k(x: *mut f32, n: usize, mx: f32) -> f32 {
    let mv = _mm256_set1_ps(mx);
    let mut s = _mm256_setzero_ps();
    let mut i = 0;
    while i < n {
        let e = exp8(_mm256_sub_ps(_mm256_loadu_ps(x.add(i)), mv));
        _mm256_storeu_ps(x.add(i), e);
        s = _mm256_add_ps(s, e);
        i += 8;
    }
    let h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
    let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    let h = _mm_add_ss(h, _mm_shuffle_ps::<1>(h, h));
    _mm_cvtss_f32(h)
}

fn mul_acc(a: &[f32], b: &[f32], y: &mut [f32]) {
    let n = y.len().min(a.len()).min(b.len());
    let n8 = n / 8 * 8;
    unsafe { mul_acc_k(a.as_ptr(), b.as_ptr(), y.as_mut_ptr(), n8) };
    for i in n8..n {
        y[i] = a[i].mul_add(b[i], y[i]);
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn mul_acc_k(a: *const f32, b: *const f32, y: *mut f32, n: usize) {
    let mut i = 0;
    while i < n {
        _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), _mm256_loadu_ps(y.add(i))));
        i += 8;
    }
}

#[inline(always)]
unsafe fn hsum8(v: __m256) -> f32 {
    let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    let h = _mm_add_ss(h, _mm_shuffle_ps::<1>(h, h));
    _mm_cvtss_f32(h)
}

fn layer_norm(x: &[f32], gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    let n = out.len();
    assert!(x.len() >= n && gamma.len() >= n && beta.len() >= n, "layer_norm: shapes");
    if n % 8 != 0 {
        return (voxasr_core::kernels::PORTABLE.layer_norm)(x, gamma, beta, eps, out);
    }
    unsafe { layer_norm_k(x.as_ptr(), gamma.as_ptr(), beta.as_ptr(), eps, out.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm_k(x: *const f32, g: *const f32, b: *const f32, eps: f32, out: *mut f32, n: usize) {
    let mut s = _mm256_setzero_ps();
    let mut i = 0;
    while i < n {
        s = _mm256_add_ps(s, _mm256_loadu_ps(x.add(i)));
        i += 8;
    }
    let mean = hsum8(s) / n as f32;
    let mv = _mm256_set1_ps(mean);
    let mut v = _mm256_setzero_ps();
    i = 0;
    while i < n {
        let d = _mm256_sub_ps(_mm256_loadu_ps(x.add(i)), mv);
        v = _mm256_add_ps(v, _mm256_mul_ps(d, d));
        i += 8;
    }
    let var = hsum8(v) / n as f32;
    let inv = _mm256_set1_ps(1.0 / (var + eps).sqrt());
    i = 0;
    while i < n {
        let d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x.add(i)), mv), inv);
        _mm256_storeu_ps(out.add(i), _mm256_add_ps(_mm256_mul_ps(d, _mm256_loadu_ps(g.add(i))), _mm256_loadu_ps(b.add(i))));
        i += 8;
    }
}
