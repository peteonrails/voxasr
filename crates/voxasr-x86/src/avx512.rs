//! The AVX-512 kernel set (F, BW, VL, plus FMA and F16C; VNNI for Q8_0).
//!
//! Shapes follow the kernels proved in transcribe-rt-asm (reimplemented here
//! as intrinsics): a 16x16 fused binary16 tile that widens weights in
//! registers and prefetches 1 KB ahead in the weight stream, an 8x32 f32
//! block (two panels), and a one-row matvec over four panels.
//!
//! Every function is a safe wrapper that checks shapes and then calls a
//! `#[target_feature]` body. They are reachable only through
//! `crate::kernel_sets`, which checks the processor first.

use std::arch::x86_64::*;
use voxasr_core::kernels::{KernelSet, PANEL, Q8_BLOCK_BYTES};
use voxasr_core::kquant::{Q4K_PANEL_BYTES, Q5K_PANEL_BYTES, Q6K_PANEL_BYTES, QK_K};
use voxasr_core::ops::Act;

pub(crate) static SET: KernelSet = KernelSet {
    name: "avx512",
    tile_rows: 16,
    tile_f16,
    block_rows: 8,
    block_panels: 2,
    block_f32,
    matvec4_f32,
    matvec4_f16,
    matvec4_q8w,
    tile_q8w,
    widen,
    q8_rows: 12,
    tile_q8,
    matvec4_q8,
    quantize_rows_q8,
    qk_rows: 12,
    tile_q4k,
    tile_q5k,
    tile_q6k,
    matvec4_q4k,
    matvec4_q5k,
    matvec4_q6k,
    quantize_rows_q8k,
    dot,
    axpy,
    epilogue,
    glu,
    bn_silu,
    exp_sum,
    mul_acc,
    layer_norm,
};

/// The VNNI-less variant uses AVX2 integer tiles/matvecs while keeping
/// AVX-512 for f32/f16, element-wise ops, and activation quantization.
pub(crate) static SET_NO_VNNI: KernelSet = KernelSet {
    name: "avx512",
    q8_rows: 4,
    tile_q8: crate::avx2::tile_q8_pub,
    matvec4_q8: crate::avx2::matvec4_q8_pub,
    qk_rows: 4,
    tile_q4k: crate::avx2::tile_q4k_pub,
    tile_q5k: crate::avx2::tile_q5k_pub,
    tile_q6k: crate::avx2::tile_q6k_pub,
    matvec4_q4k: crate::avx2::matvec4_q4k_pub,
    matvec4_q5k: crate::avx2::matvec4_q5k_pub,
    matvec4_q6k: crate::avx2::matvec4_q6k_pub,
    ..SET
};

const PREFETCH_HALVES: usize = 512;

fn tile_f16(x: &[f32], w: &[u16], y: &mut [f32]) {
    assert!(w.len() % PANEL == 0 && x.len() == w.len() && y.len() == 16 * PANEL, "tile_f16: shapes");
    unsafe { tile_f16_k(x.as_ptr(), w.as_ptr(), w.len() / PANEL, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c,avx2")]
unsafe fn tile_f16_k(x: *const f32, w: *const u16, k: usize, y: *mut f32) {
    let mut acc = [_mm512_setzero_ps(); 16];
    for j in 0..16 {
        acc[j] = _mm512_loadu_ps(y.add(16 * j));
    }
    for c in 0..k {
        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(c * PANEL + PREFETCH_HALVES) as *const i8);
        let wv = _mm512_cvtph_ps(_mm256_loadu_si256(w.add(c * PANEL) as *const __m256i));
        let xr = x.add(c * 16);
        for j in 0..16 {
            acc[j] = _mm512_fmadd_ps(_mm512_set1_ps(*xr.add(j)), wv, acc[j]);
        }
    }
    for j in 0..16 {
        _mm512_storeu_ps(y.add(16 * j), acc[j]);
    }
}

fn block_f32(x: &[f32], w: &[f32], y: &mut [f32]) {
    assert!(w.len() % (2 * PANEL) == 0 && x.len() * 4 == w.len() && y.len() == 8 * 2 * PANEL, "block_f32: shapes");
    let k = x.len() / 8;
    unsafe { block_f32_k(x.as_ptr(), w.as_ptr(), w.as_ptr().add(k * PANEL), k, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn block_f32_k(x: *const f32, w0: *const f32, w1: *const f32, k: usize, y: *mut f32) {
    let mut a = [_mm512_setzero_ps(); 16];
    for j in 0..8 {
        a[2 * j] = _mm512_loadu_ps(y.add(32 * j));
        a[2 * j + 1] = _mm512_loadu_ps(y.add(32 * j + 16));
    }
    for c in 0..k {
        let v0 = _mm512_loadu_ps(w0.add(c * PANEL));
        let v1 = _mm512_loadu_ps(w1.add(c * PANEL));
        let xr = x.add(c * 8);
        for j in 0..8 {
            let s = _mm512_set1_ps(*xr.add(j));
            a[2 * j] = _mm512_fmadd_ps(s, v0, a[2 * j]);
            a[2 * j + 1] = _mm512_fmadd_ps(s, v1, a[2 * j + 1]);
        }
    }
    for j in 0..8 {
        _mm512_storeu_ps(y.add(32 * j), a[2 * j]);
        _mm512_storeu_ps(y.add(32 * j + 16), a[2 * j + 1]);
    }
}

fn matvec4_f32(x: &[f32], w: &[f32], y: &mut [f32]) {
    assert!(w.len() == 4 * x.len() * PANEL && y.len() == 4 * PANEL, "matvec4: shapes");
    unsafe { matvec4_k(x.as_ptr(), w.as_ptr(), x.len(), y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn matvec4_k(x: *const f32, w: *const f32, k: usize, y: *mut f32) {
    let mut a = [_mm512_setzero_ps(); 4];
    let ps = k * PANEL;
    for c in 0..k {
        let s = _mm512_set1_ps(*x.add(c));
        for p in 0..4 {
            a[p] = _mm512_fmadd_ps(s, _mm512_loadu_ps(w.add(p * ps + c * PANEL)), a[p]);
        }
    }
    for p in 0..4 {
        _mm512_storeu_ps(y.add(p * PANEL), a[p]);
    }
}

fn matvec4_f16(x: &[f32], w: &[u16], y: &mut [f32]) {
    assert!(w.len() == 4 * x.len() * PANEL && y.len() == 4 * PANEL, "matvec4: shapes");
    unsafe { matvec4_f16_k(x.as_ptr(), w.as_ptr(), x.len(), y.as_mut_ptr()) }
}

/// `matvec4_k` with the weights widened in registers.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c,avx2")]
unsafe fn matvec4_f16_k(x: *const f32, w: *const u16, k: usize, y: *mut f32) {
    let mut a = [_mm512_setzero_ps(); 4];
    let ps = k * PANEL;
    for c in 0..k {
        let s = _mm512_set1_ps(*x.add(c));
        for p in 0..4 {
            let wv = _mm512_cvtph_ps(_mm256_loadu_si256(w.add(p * ps + c * PANEL) as *const __m256i));
            a[p] = _mm512_fmadd_ps(s, wv, a[p]);
        }
    }
    for p in 0..4 {
        _mm512_storeu_ps(y.add(p * PANEL), a[p]);
    }
}

fn matvec4_q8w(x: &[f32], q: &[i8], d: &[f32], y: &mut [f32]) {
    let k = x.len();
    assert!(k % 32 == 0 && q.len() == 4 * k * PANEL && d.len() == 4 * (k / 32) * PANEL && y.len() == 4 * PANEL, "matvec4_q8w: shapes");
    unsafe { matvec4_q8w_k(x.as_ptr(), q.as_ptr(), d.as_ptr(), k, y.as_mut_ptr()) }
}

/// Sixteen int8 weights times their scales: exact, as `to_f32` dequantizes.
#[inline(always)]
unsafe fn dequant16(q: *const i8, d: *const f32) -> __m512 {
    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q as *const __m128i))), _mm512_loadu_ps(d))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn matvec4_q8w_k(x: *const f32, q: *const i8, d: *const f32, k: usize, y: *mut f32) {
    let mut a = [_mm512_setzero_ps(); 4];
    let (qs, ds) = (k * PANEL, (k / 32) * PANEL);
    for c in 0..k {
        let s = _mm512_set1_ps(*x.add(c));
        for p in 0..4 {
            let w = dequant16(q.add(p * qs + c * PANEL), d.add(p * ds + (c / 32) * PANEL));
            a[p] = _mm512_fmadd_ps(s, w, a[p]);
        }
    }
    for p in 0..4 {
        _mm512_storeu_ps(y.add(p * PANEL), a[p]);
    }
}

fn tile_q8w(x: &[f32], q: &[i8], d: &[f32], y: &mut [f32]) {
    let k = q.len() / PANEL;
    assert!(k % 32 == 0 && q.len() == k * PANEL && d.len() == (k / 32) * PANEL && x.len() == 16 * k && y.len() == 16 * PANEL, "tile_q8w: shapes");
    unsafe { tile_q8w_k(x.as_ptr(), q.as_ptr(), d.as_ptr(), k, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn tile_q8w_k(x: *const f32, q: *const i8, d: *const f32, k: usize, y: *mut f32) {
    let mut acc = [_mm512_setzero_ps(); 16];
    for j in 0..16 {
        acc[j] = _mm512_loadu_ps(y.add(16 * j));
    }
    for c in 0..k {
        let wv = dequant16(q.add(c * PANEL), d.add((c / 32) * PANEL));
        let xr = x.add(c * 16);
        for j in 0..16 {
            acc[j] = _mm512_fmadd_ps(_mm512_set1_ps(*xr.add(j)), wv, acc[j]);
        }
    }
    for j in 0..16 {
        _mm512_storeu_ps(y.add(16 * j), acc[j]);
    }
}

fn widen(src: &[u16], dst: &mut [f32]) {
    assert!(src.len() == dst.len(), "widen: lengths differ");
    let n = src.len() / 16 * 16;
    unsafe { widen_k(src.as_ptr(), dst.as_mut_ptr(), n) };
    for i in n..src.len() {
        dst[i] = voxasr_core::kernels::f16_to_f32(src[i]);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,avx2")]
unsafe fn widen_k(src: *const u16, dst: *mut f32, n: usize) {
    let mut i = 0;
    while i < n {
        _mm512_storeu_ps(dst.add(i), _mm512_cvtph_ps(_mm256_loadu_si256(src.add(i) as *const __m256i)));
        i += 16;
    }
}

fn tile_q8(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % Q8_BLOCK_BYTES == 0, "tile_q8: shapes");
    let nb = w.len() / Q8_BLOCK_BYTES;
    assert!(xq.len() == nb * 12 * 32 && xd.len() == nb * 12 && y.len() == 12 * PANEL, "tile_q8: shapes");
    unsafe { tile_q8_12_k(xq.as_ptr(), xd.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// Inline `vpdpbusd` wrapper: avoids a stdarch/LLVM intrinsic signature
/// mismatch on external-LLVM rustc toolchains (e.g. NixOS nixpkgs).
#[inline(always)]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dpbusd_epi32(mut acc: __m512i, a: __m512i, b: __m512i) -> __m512i {
    std::arch::asm!(
        "vpdpbusd {acc}, {a}, {b}",
        acc = inout(zmm_reg) acc,
        a = in(zmm_reg) a,
        b = in(zmm_reg) b,
        options(pure, nomem, nostack),
    );
    acc
}

/// Inline `vpdpbusd` with EVEX `{1to16}` 32-bit broadcast memory operand at a
/// compile-time byte offset from `base` so LLVM emits zero `lea`/`add` insns.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dpbusd_bcst_off<const OFF: usize>(mut acc: __m512i, a: __m512i, base: *const u8) -> __m512i {
    std::arch::asm!(
        "vpdpbusd {acc}, {a}, dword ptr [{base} + {off}]{{1to16}}",
        acc = inout(zmm_reg) acc,
        a = in(zmm_reg) a,
        base = in(reg) base,
        off = const OFF,
        options(pure, readonly, nostack),
    );
    acc
}

/// Inline `vpxord` with EVEX `{1to16}` 32-bit broadcast memory operand: loads,
/// broadcasts, and flips sign bits in a single instruction.
#[inline(always)]
#[target_feature(enable = "avx512f")]
unsafe fn xor_bcst_off<const OFF: usize>(flip: __m512i, base: *const u8) -> __m512i {
    let out: __m512i;
    std::arch::asm!(
        "vpxord {out}, {flip}, dword ptr [{base} + {off}]{{1to16}}",
        out = out(zmm_reg) out,
        flip = in(zmm_reg) flip,
        base = in(reg) base,
        off = const OFF,
        options(pure, readonly, nostack),
    );
    out
}

/// Inline `vpdpwssd` wrapper (multiply signed i16 pairs and accumulate i32).
#[inline(always)]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dpwssd_epi32(mut acc: __m512i, a: __m512i, b: __m512i) -> __m512i {
    std::arch::asm!(
        "vpdpwssd {acc}, {a}, {b}",
        acc = inout(zmm_reg) acc,
        a = in(zmm_reg) a,
        b = in(zmm_reg) b,
        options(pure, nomem, nostack),
    );
    acc
}

/// Inline `vpdpwssd` with EVEX `{1to16}` 32-bit broadcast memory operand.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dpwssd_bcst_off<const OFF: usize>(mut acc: __m512i, a: __m512i, base: *const u8) -> __m512i {
    std::arch::asm!(
        "vpdpwssd {acc}, {a}, dword ptr [{base} + {off}]{{1to16}}",
        acc = inout(zmm_reg) acc,
        a = in(zmm_reg) a,
        base = in(reg) base,
        off = const OFF,
        options(pure, readonly, nostack),
    );
    acc
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn tile_q8_12_k(xq: *const u8, xd: *const f32, w: *const u8, nb: usize, y: *mut f32) {
    const R: usize = 12;
    let mut accf = [_mm512_setzero_ps(); R];
    for j in 0..R {
        accf[j] = _mm512_loadu_ps(y.add(16 * j));
    }
    let flip = _mm512_set1_epi8(-128);
    for b in 0..nb {
        let blk = w.add(b * Q8_BLOCK_BYTES);
        let sc = _mm512_loadu_ps(blk as *const f32);
        let corr = _mm512_loadu_si512(blk.add(64) as *const __m512i);
        let mut acc = [_mm512_setzero_si512(); R];
        let x_b = xq.add(b * R * 32);
        for g in 0..8 {
            let wv = _mm512_loadu_si512(blk.add(128 + g * 64) as *const __m512i);
            let x_g = x_b.add(g * 4);
            acc[0] = dpbusd_epi32(acc[0], xor_bcst_off::<0>(flip, x_g), wv);
            acc[1] = dpbusd_epi32(acc[1], xor_bcst_off::<32>(flip, x_g), wv);
            acc[2] = dpbusd_epi32(acc[2], xor_bcst_off::<64>(flip, x_g), wv);
            acc[3] = dpbusd_epi32(acc[3], xor_bcst_off::<96>(flip, x_g), wv);
            acc[4] = dpbusd_epi32(acc[4], xor_bcst_off::<128>(flip, x_g), wv);
            acc[5] = dpbusd_epi32(acc[5], xor_bcst_off::<160>(flip, x_g), wv);
            acc[6] = dpbusd_epi32(acc[6], xor_bcst_off::<192>(flip, x_g), wv);
            acc[7] = dpbusd_epi32(acc[7], xor_bcst_off::<224>(flip, x_g), wv);
            acc[8] = dpbusd_epi32(acc[8], xor_bcst_off::<256>(flip, x_g), wv);
            acc[9] = dpbusd_epi32(acc[9], xor_bcst_off::<288>(flip, x_g), wv);
            acc[10] = dpbusd_epi32(acc[10], xor_bcst_off::<320>(flip, x_g), wv);
            acc[11] = dpbusd_epi32(acc[11], xor_bcst_off::<352>(flip, x_g), wv);
        }
        for j in 0..R {
            let s = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[j], corr));
            let d = _mm512_mul_ps(sc, _mm512_set1_ps(*xd.add(b * R + j)));
            accf[j] = _mm512_fmadd_ps(s, d, accf[j]);
        }
    }
    for j in 0..R {
        _mm512_storeu_ps(y.add(16 * j), accf[j]);
    }
}

fn matvec4_q8(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q8_BLOCK_BYTES) == 0, "matvec4_q8: shapes");
    let nb = w.len() / (4 * Q8_BLOCK_BYTES);
    assert!(xq.len() == nb * 32 && xd.len() == nb && y.len() == 4 * PANEL, "matvec4_q8: shapes");
    unsafe { matvec4_q8_k(xq.as_ptr(), xd.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn matvec4_q8_k(xq: *const u8, xd: *const f32, w: *const u8, nb: usize, y: *mut f32) {
    let plen = nb * Q8_BLOCK_BYTES;
    let flip = _mm512_set1_epi8(-128);
    let mut accf = [_mm512_setzero_ps(); 4];
    for b in 0..nb {
        let blks = [
            w.add(b * Q8_BLOCK_BYTES),
            w.add(plen + b * Q8_BLOCK_BYTES),
            w.add(2 * plen + b * Q8_BLOCK_BYTES),
            w.add(3 * plen + b * Q8_BLOCK_BYTES),
        ];
        let mut acc = [_mm512_setzero_si512(); 4];
        let x_b = xq.add(b * 32);
        for g in 0..8 {
            let xb = xor_bcst_off::<0>(flip, x_b.add(g * 4));
            let off = 128 + g * 64;
            for p in 0..4 {
                let wv = _mm512_loadu_si512(blks[p].add(off) as *const __m512i);
                acc[p] = dpbusd_epi32(acc[p], xb, wv);
            }
        }
        let xdb = _mm512_set1_ps(*xd.add(b));
        for p in 0..4 {
            let sc = _mm512_loadu_ps(blks[p] as *const f32);
            let corr = _mm512_loadu_si512(blks[p].add(64) as *const __m512i);
            let s = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[p], corr));
            accf[p] = _mm512_fmadd_ps(s, _mm512_mul_ps(sc, xdb), accf[p]);
        }
    }
    for p in 0..4 {
        _mm512_storeu_ps(y.add(16 * p), accf[p]);
    }
}

fn quantize_rows_q8(x: &[f32], t: usize, k: usize, rows: usize, b: usize, q: &mut [u8], d: &mut [f32]) {
    assert!(k % 32 == 0, "quantize_rows_q8: k");
    let nb = k / 32;
    assert!(x.len() >= t * k && q.len() >= nb * rows * 32 && d.len() >= nb * rows, "quantize_rows_q8: shapes");
    unsafe { quantize_rows_q8_k(x.as_ptr(), t, k, rows, b, q.as_mut_ptr(), d.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,avx2")]
unsafe fn quantize_rows_q8_k(x: *const f32, t: usize, k: usize, rows: usize, b: usize, q: *mut u8, d: *mut f32) {
    let nb = k / 32;
    let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
    let v127 = _mm512_set1_epi32(127);
    let vn127 = _mm512_set1_epi32(-127);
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
            let v0 = _mm512_loadu_ps(src);
            let v1 = _mm512_loadu_ps(src.add(16));
            let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
            let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
            let amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, _mm512_max_ps(a1, _mm512_setzero_ps())));
            let dd = amax / 127.0;
            let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
            let vid = _mm512_set1_ps(id);
            let i0 = _mm512_max_epi32(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vid)), v127), vn127);
            let i1 = _mm512_max_epi32(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, vid)), v127), vn127);
            let qo = q.add(at * 32);
            _mm_storeu_si128(qo as *mut __m128i, _mm512_cvtepi32_epi8(i0));
            _mm_storeu_si128(qo.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(i1));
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
unsafe fn quantize_rows_q8k_k(x: *const f32, t: usize, k: usize, rows: usize, b: usize, q: *mut u8, d: *mut f32, s: *mut i32) {
    let nb = k / QK_K;
    let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
    let v127 = _mm512_set1_epi32(127);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let z512 = _mm512_setzero_si512();
    for j in 0..rows {
        let r = b * rows + j;
        if r >= t {
            for blk in 0..nb {
                let at = blk * rows + j;
                let qo = q.add(at * QK_K);
                for c in 0..4 {
                    _mm512_storeu_si512(qo.add(c * 64) as *mut __m512i, z512);
                }
                _mm512_storeu_si512(s.add(at * 16) as *mut __m512i, z512);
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
            let mut m0 = _mm512_setzero_ps();
            let mut m1 = _mm512_setzero_ps();
            let mut m2 = _mm512_setzero_ps();
            let mut m3 = _mm512_setzero_ps();
            let mut i = 0;
            while i < QK_K {
                let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(src.add(i))), abs_mask));
                let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(src.add(i + 16))), abs_mask));
                let a2 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(src.add(i + 32))), abs_mask));
                let a3 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(src.add(i + 48))), abs_mask));
                m0 = _mm512_max_ps(a0, m0);
                m1 = _mm512_max_ps(a1, m1);
                m2 = _mm512_max_ps(a2, m2);
                m3 = _mm512_max_ps(a3, m3);
                i += 64;
            }
            let amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));
            if amax == 0.0 {
                for c in 0..4 {
                    _mm512_storeu_si512(qo.add(c * 64) as *mut __m512i, z512);
                }
                _mm512_storeu_si512(so as *mut __m512i, z512);
                *d.add(at) = 0.0;
                continue;
            }
            // Find the first element with |v| == amax to preserve exact ggml sign rule.
            let v_amax = _mm512_set1_ps(amax);
            let mut max = amax;
            i = 0;
            while i < QK_K {
                let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(src.add(i))), abs_mask));
                let mask = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(av, v_amax);
                if mask != 0 {
                    max = *src.add(i + mask.trailing_zeros() as usize);
                    break;
                }
                i += 16;
            }
            let iscale = -127.0f32 / max;
            *d.add(at) = 1.0 / iscale;
            let v_iscale = _mm512_set1_ps(iscale);
            for g4 in 0..4 {
                let base = g4 * 64;
                let q0 = _mm512_cvtepi32_epi8(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(src.add(base)), v_iscale)), v127));
                let q1 = _mm512_cvtepi32_epi8(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(src.add(base + 16)), v_iscale)), v127));
                let q2 = _mm512_cvtepi32_epi8(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(src.add(base + 32)), v_iscale)), v127));
                let q3 = _mm512_cvtepi32_epi8(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(src.add(base + 48)), v_iscale)), v127));
                let q01 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(q0), q1);
                let q23 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(q2), q3);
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

fn qk_shapes(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &[f32], panel: usize, rows: usize) -> usize {
    assert!(w.len() % panel == 0, "tile_qk: shapes");
    let nb = w.len() / panel;
    assert!(xq.len() == nb * rows * QK_K && xd.len() == nb * rows && xs.len() == nb * rows * 16 && y.len() == rows * PANEL, "tile_qk: shapes");
    nb
}

fn tile_q4k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q4K_PANEL_BYTES, 12);
    unsafe { tile_q4k_12_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// See `kquant::tile_q4k_rows` for the contract: exact integer sums per
/// super-block, then the same two FMAs. 12-row blocking keeps `isum[12]` and
/// `dot[12]` in 24 of the 32 ZMM registers and amortizes weight loads and
/// nibble unpacking across 12 rows using EVEX `{1to16}` broadcast operands.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn tile_q4k_12_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    const R: usize = 12;
    let m4 = _mm512_set1_epi8(0x0f);
    let sign = _mm512_set1_ps(-0.0);
    for b in 0..nb {
        let blk = w.add(b * Q4K_PANEL_BYTES);
        let mut isum = [_mm512_setzero_si512(); R];
        let x_b = xq.add(b * R * QK_K);
        for j in 0..8 {
            let mut dot = [_mm512_setzero_si512(); R];
            let w_j = blk.add(384 + j * 4 * 64);
            let x_j = x_b.add(32 * j);
            for v in 0..4 {
                let wv = _mm512_loadu_si512(w_j.add(v * 64) as *const __m512i);
                let lo = _mm512_and_si512(wv, m4);
                let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(wv), m4);
                let xv = x_j.add(4 * v);
                dot[0] = dpbusd_bcst_off::<0>(dot[0], lo, xv);
                dot[1] = dpbusd_bcst_off::<256>(dot[1], lo, xv);
                dot[2] = dpbusd_bcst_off::<512>(dot[2], lo, xv);
                dot[3] = dpbusd_bcst_off::<768>(dot[3], lo, xv);
                dot[4] = dpbusd_bcst_off::<1024>(dot[4], lo, xv);
                dot[5] = dpbusd_bcst_off::<1280>(dot[5], lo, xv);
                dot[6] = dpbusd_bcst_off::<1536>(dot[6], lo, xv);
                dot[7] = dpbusd_bcst_off::<1792>(dot[7], lo, xv);
                dot[8] = dpbusd_bcst_off::<2048>(dot[8], lo, xv);
                dot[9] = dpbusd_bcst_off::<2304>(dot[9], lo, xv);
                dot[10] = dpbusd_bcst_off::<2560>(dot[10], lo, xv);
                dot[11] = dpbusd_bcst_off::<2816>(dot[11], lo, xv);
                dot[0] = dpbusd_bcst_off::<16>(dot[0], hi, xv);
                dot[1] = dpbusd_bcst_off::<272>(dot[1], hi, xv);
                dot[2] = dpbusd_bcst_off::<528>(dot[2], hi, xv);
                dot[3] = dpbusd_bcst_off::<784>(dot[3], hi, xv);
                dot[4] = dpbusd_bcst_off::<1040>(dot[4], hi, xv);
                dot[5] = dpbusd_bcst_off::<1296>(dot[5], hi, xv);
                dot[6] = dpbusd_bcst_off::<1552>(dot[6], hi, xv);
                dot[7] = dpbusd_bcst_off::<1808>(dot[7], hi, xv);
                dot[8] = dpbusd_bcst_off::<2064>(dot[8], hi, xv);
                dot[9] = dpbusd_bcst_off::<2320>(dot[9], hi, xv);
                dot[10] = dpbusd_bcst_off::<2576>(dot[10], hi, xv);
                dot[11] = dpbusd_bcst_off::<2832>(dot[11], hi, xv);
            }
            let sc = _mm512_cvtepu8_epi32(_mm_loadu_si128(blk.add(128 + j * 16) as *const __m128i));
            for r in 0..R {
                isum[r] = _mm512_add_epi32(isum[r], _mm512_mullo_epi32(dot[r], sc));
            }
        }
        // Pack each row's 16 sub-block sums into 4 pairs of i16 (`s[2j]+s[2j+1]`)
        // using SIMD horizontal adds so `msum` runs with fused `{1to16}` vpdpwssd.
        let mut spairs = [0i32; R * 4];
        for r in 0..R {
            let s = xs.add((b * R + r) * 16);
            let a = _mm_hadd_epi32(_mm_loadu_si128(s as *const __m128i), _mm_loadu_si128(s.add(4) as *const __m128i));
            let c = _mm_hadd_epi32(_mm_loadu_si128(s.add(8) as *const __m128i), _mm_loadu_si128(s.add(12) as *const __m128i));
            _mm_storeu_si128(spairs.as_mut_ptr().add(r * 4) as *mut __m128i, _mm_packs_epi32(a, c));
        }
        let sp = spairs.as_ptr() as *const u8;
        let mut msum = [_mm512_setzero_si512(); R];
        for jp in 0..4 {
            let m0 = _mm_loadu_si128(blk.add(256 + (2 * jp) * 16) as *const __m128i);
            let m1 = _mm_loadu_si128(blk.add(256 + (2 * jp + 1) * 16) as *const __m128i);
            let lo = _mm_unpacklo_epi8(m0, m1);
            let hi = _mm_unpackhi_epi8(m0, m1);
            let m01 = _mm512_cvtepu8_epi16(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi));
            let sbase = sp.add(jp * 4);
            msum[0] = dpwssd_bcst_off::<0>(msum[0], m01, sbase);
            msum[1] = dpwssd_bcst_off::<16>(msum[1], m01, sbase);
            msum[2] = dpwssd_bcst_off::<32>(msum[2], m01, sbase);
            msum[3] = dpwssd_bcst_off::<48>(msum[3], m01, sbase);
            msum[4] = dpwssd_bcst_off::<64>(msum[4], m01, sbase);
            msum[5] = dpwssd_bcst_off::<80>(msum[5], m01, sbase);
            msum[6] = dpwssd_bcst_off::<96>(msum[6], m01, sbase);
            msum[7] = dpwssd_bcst_off::<112>(msum[7], m01, sbase);
            msum[8] = dpwssd_bcst_off::<128>(msum[8], m01, sbase);
            msum[9] = dpwssd_bcst_off::<144>(msum[9], m01, sbase);
            msum[10] = dpwssd_bcst_off::<160>(msum[10], m01, sbase);
            msum[11] = dpwssd_bcst_off::<176>(msum[11], m01, sbase);
        }
        let dv = _mm512_loadu_ps(blk as *const f32);
        let mv = _mm512_loadu_ps(blk.add(64) as *const f32);
        for r in 0..R {
            let xdr = _mm512_set1_ps(*xd.add(b * R + r));
            let dl = _mm512_mul_ps(dv, xdr);
            let ml = _mm512_xor_ps(_mm512_mul_ps(mv, xdr), sign);
            let mut acc = _mm512_loadu_ps(y.add(16 * r));
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[r]), dl, acc);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(msum[r]), ml, acc);
            _mm512_storeu_ps(y.add(16 * r), acc);
        }
    }
}

fn tile_q5k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q5K_PANEL_BYTES, 12);
    unsafe { tile_q5k_12_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// See `kquant::tile_q5k_rows`. 12-row blocking keeps `isum[12]` and `dot[12]`
/// in 24 ZMM registers with zero spills inside the inner loop.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn tile_q5k_12_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    const R: usize = 12;
    let sign = _mm512_set1_ps(-0.0);
    for b in 0..nb {
        let blk = w.add(b * Q5K_PANEL_BYTES);
        let mut isum = [_mm512_setzero_si512(); R];
        let x_b = xq.add(b * R * QK_K);
        for j in 0..8 {
            let mut dot = [_mm512_setzero_si512(); R];
            let w_j = blk.add(384 + j * 8 * 64);
            let x_j = x_b.add(32 * j);
            for v in 0..8 {
                let wv = _mm512_loadu_si512(w_j.add(v * 64) as *const __m512i);
                let xv = x_j.add(4 * v);
                dot[0] = dpbusd_bcst_off::<0>(dot[0], wv, xv);
                dot[1] = dpbusd_bcst_off::<256>(dot[1], wv, xv);
                dot[2] = dpbusd_bcst_off::<512>(dot[2], wv, xv);
                dot[3] = dpbusd_bcst_off::<768>(dot[3], wv, xv);
                dot[4] = dpbusd_bcst_off::<1024>(dot[4], wv, xv);
                dot[5] = dpbusd_bcst_off::<1280>(dot[5], wv, xv);
                dot[6] = dpbusd_bcst_off::<1536>(dot[6], wv, xv);
                dot[7] = dpbusd_bcst_off::<1792>(dot[7], wv, xv);
                dot[8] = dpbusd_bcst_off::<2048>(dot[8], wv, xv);
                dot[9] = dpbusd_bcst_off::<2304>(dot[9], wv, xv);
                dot[10] = dpbusd_bcst_off::<2560>(dot[10], wv, xv);
                dot[11] = dpbusd_bcst_off::<2816>(dot[11], wv, xv);
            }
            let sc = _mm512_cvtepu8_epi32(_mm_loadu_si128(blk.add(128 + j * 16) as *const __m128i));
            for r in 0..R {
                isum[r] = _mm512_add_epi32(isum[r], _mm512_mullo_epi32(dot[r], sc));
            }
        }
        let mut spairs = [0i32; R * 4];
        for r in 0..R {
            let s = xs.add((b * R + r) * 16);
            let a = _mm_hadd_epi32(_mm_loadu_si128(s as *const __m128i), _mm_loadu_si128(s.add(4) as *const __m128i));
            let c = _mm_hadd_epi32(_mm_loadu_si128(s.add(8) as *const __m128i), _mm_loadu_si128(s.add(12) as *const __m128i));
            _mm_storeu_si128(spairs.as_mut_ptr().add(r * 4) as *mut __m128i, _mm_packs_epi32(a, c));
        }
        let sp = spairs.as_ptr() as *const u8;
        let mut msum = [_mm512_setzero_si512(); R];
        for jp in 0..4 {
            let m0 = _mm_loadu_si128(blk.add(256 + (2 * jp) * 16) as *const __m128i);
            let m1 = _mm_loadu_si128(blk.add(256 + (2 * jp + 1) * 16) as *const __m128i);
            let lo = _mm_unpacklo_epi8(m0, m1);
            let hi = _mm_unpackhi_epi8(m0, m1);
            let m01 = _mm512_cvtepu8_epi16(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi));
            let sbase = sp.add(jp * 4);
            msum[0] = dpwssd_bcst_off::<0>(msum[0], m01, sbase);
            msum[1] = dpwssd_bcst_off::<16>(msum[1], m01, sbase);
            msum[2] = dpwssd_bcst_off::<32>(msum[2], m01, sbase);
            msum[3] = dpwssd_bcst_off::<48>(msum[3], m01, sbase);
            msum[4] = dpwssd_bcst_off::<64>(msum[4], m01, sbase);
            msum[5] = dpwssd_bcst_off::<80>(msum[5], m01, sbase);
            msum[6] = dpwssd_bcst_off::<96>(msum[6], m01, sbase);
            msum[7] = dpwssd_bcst_off::<112>(msum[7], m01, sbase);
            msum[8] = dpwssd_bcst_off::<128>(msum[8], m01, sbase);
            msum[9] = dpwssd_bcst_off::<144>(msum[9], m01, sbase);
            msum[10] = dpwssd_bcst_off::<160>(msum[10], m01, sbase);
            msum[11] = dpwssd_bcst_off::<176>(msum[11], m01, sbase);
        }
        let dv = _mm512_loadu_ps(blk as *const f32);
        let mv = _mm512_loadu_ps(blk.add(64) as *const f32);
        for r in 0..R {
            let xdr = _mm512_set1_ps(*xd.add(b * R + r));
            let dl = _mm512_mul_ps(dv, xdr);
            let ml = _mm512_xor_ps(_mm512_mul_ps(mv, xdr), sign);
            let mut acc = _mm512_loadu_ps(y.add(16 * r));
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[r]), dl, acc);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(msum[r]), ml, acc);
            _mm512_storeu_ps(y.add(16 * r), acc);
        }
    }
}

fn matvec4_q5k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q5K_PANEL_BYTES) == 0, "matvec4_q5k: shapes");
    let nb = w.len() / (4 * Q5K_PANEL_BYTES);
    assert!(xq.len() == nb * QK_K && xd.len() == nb && xs.len() == nb * 16 && y.len() == 4 * PANEL, "matvec4_q5k: shapes");
    unsafe { matvec4_q5k_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn matvec4_q5k_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let plen = nb * Q5K_PANEL_BYTES;
    let sign = _mm512_set1_ps(-0.0);
    let mut accf = [_mm512_setzero_ps(); 4];
    for b in 0..nb {
        let blks = [
            w.add(b * Q5K_PANEL_BYTES),
            w.add(plen + b * Q5K_PANEL_BYTES),
            w.add(2 * plen + b * Q5K_PANEL_BYTES),
            w.add(3 * plen + b * Q5K_PANEL_BYTES),
        ];
        let mut isum = [_mm512_setzero_si512(); 4];
        let mut msum = [_mm512_setzero_si512(); 4];
        let x_b = xq.add(b * QK_K);
        let sb = xs.add(b * 16);
        for j in 0..8 {
            let mut dot = [_mm512_setzero_si512(); 4];
            let x_j = x_b.add(32 * j);
            for v in 0..8 {
                let xv = _mm512_set1_epi32(std::ptr::read_unaligned(x_j.add(4 * v) as *const i32));
                let off = 384 + (j * 8 + v) * 64;
                for p in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(blks[p].wrapping_add(off + 512) as *const i8);
                    let wv = _mm512_loadu_si512(blks[p].add(off) as *const __m512i);
                    dot[p] = dpbusd_epi32(dot[p], wv, xv);
                }
            }
            let sp = _mm512_set1_epi32(*sb.add(2 * j) + *sb.add(2 * j + 1));
            for p in 0..4 {
                let sc = _mm512_cvtepu8_epi32(_mm_loadu_si128(blks[p].add(128 + j * 16) as *const __m128i));
                let mn = _mm512_cvtepu8_epi32(_mm_loadu_si128(blks[p].add(256 + j * 16) as *const __m128i));
                isum[p] = _mm512_add_epi32(isum[p], _mm512_mullo_epi32(dot[p], sc));
                msum[p] = _mm512_add_epi32(msum[p], _mm512_mullo_epi32(mn, sp));
            }
        }
        let xdb = _mm512_set1_ps(*xd.add(b));
        for p in 0..4 {
            let dl = _mm512_mul_ps(_mm512_loadu_ps(blks[p] as *const f32), xdb);
            let ml = _mm512_xor_ps(_mm512_mul_ps(_mm512_loadu_ps(blks[p].add(64) as *const f32), xdb), sign);
            accf[p] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[p]), dl, accf[p]);
            accf[p] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(msum[p]), ml, accf[p]);
        }
    }
    for p in 0..4 {
        _mm512_storeu_ps(y.add(16 * p), accf[p]);
    }
}

fn matvec4_q4k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q4K_PANEL_BYTES) == 0, "matvec4_q4k: shapes");
    let nb = w.len() / (4 * Q4K_PANEL_BYTES);
    assert!(xq.len() == nb * QK_K && xd.len() == nb && xs.len() == nb * 16 && y.len() == 4 * PANEL, "matvec4_q4k: shapes");
    unsafe { matvec4_q4k_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn matvec4_q4k_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let plen = nb * Q4K_PANEL_BYTES;
    let m4 = _mm512_set1_epi8(0x0f);
    let sign = _mm512_set1_ps(-0.0);
    let mut accf = [_mm512_setzero_ps(); 4];
    for b in 0..nb {
        let blks = [
            w.add(b * Q4K_PANEL_BYTES),
            w.add(plen + b * Q4K_PANEL_BYTES),
            w.add(2 * plen + b * Q4K_PANEL_BYTES),
            w.add(3 * plen + b * Q4K_PANEL_BYTES),
        ];
        if b + 1 < nb {
            for p in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(blks[p].add(Q4K_PANEL_BYTES) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(blks[p].add(Q4K_PANEL_BYTES + 384) as *const i8);
            }
        }
        let mut isum = [_mm512_setzero_si512(); 4];
        let x_b = xq.add(b * QK_K);
        for j in 0..8 {
            let mut dot = [_mm512_setzero_si512(); 4];
            let x_j = x_b.add(32 * j);
            for v in 0..4 {
                let off = 384 + (j * 4 + v) * 64;
                let xv = x_j.add(4 * v);
                for p in 0..4 {
                    let wv = _mm512_loadu_si512(blks[p].add(off) as *const __m512i);
                    let lo = _mm512_and_si512(wv, m4);
                    let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(wv), m4);
                    dot[p] = dpbusd_bcst_off::<0>(dot[p], lo, xv);
                    dot[p] = dpbusd_bcst_off::<16>(dot[p], hi, xv);
                }
            }
            for p in 0..4 {
                let sc = _mm512_cvtepu8_epi32(_mm_loadu_si128(blks[p].add(128 + j * 16) as *const __m128i));
                isum[p] = _mm512_add_epi32(isum[p], _mm512_mullo_epi32(dot[p], sc));
            }
        }
        let s = xs.add(b * 16);
        let mut msum = [_mm512_setzero_si512(); 4];
        for jp in 0..4 {
            let s0 = (*s.add(4 * jp) + *s.add(4 * jp + 1)) as i16 as u16 as u32;
            let s1 = (*s.add(4 * jp + 2) + *s.add(4 * jp + 3)) as i16 as u16 as u32;
            let pair = _mm512_set1_epi32((s0 | (s1 << 16)) as i32);
            for p in 0..4 {
                let m0 = _mm_loadu_si128(blks[p].add(256 + (2 * jp) * 16) as *const __m128i);
                let m1 = _mm_loadu_si128(blks[p].add(256 + (2 * jp + 1) * 16) as *const __m128i);
                let lo = _mm_unpacklo_epi8(m0, m1);
                let hi = _mm_unpackhi_epi8(m0, m1);
                let m01 = _mm512_cvtepu8_epi16(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi));
                msum[p] = dpwssd_epi32(msum[p], m01, pair);
            }
        }
        let xdb = _mm512_set1_ps(*xd.add(b));
        for p in 0..4 {
            let dv = _mm512_loadu_ps(blks[p] as *const f32);
            let mv = _mm512_loadu_ps(blks[p].add(64) as *const f32);
            let dl = _mm512_mul_ps(dv, xdb);
            let ml = _mm512_xor_ps(_mm512_mul_ps(mv, xdb), sign);
            accf[p] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[p]), dl, accf[p]);
            accf[p] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(msum[p]), ml, accf[p]);
        }
    }
    for p in 0..4 {
        _mm512_storeu_ps(y.add(16 * p), accf[p]);
    }
}

fn tile_q6k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q6K_PANEL_BYTES, 12);
    unsafe { tile_q6k_12_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// See `kquant::tile_q6k_rows`. 12-row blocking keeps `isum[12]` and `dot[12]`
/// in 24 ZMM registers with zero spills inside the inner loop.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn tile_q6k_12_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    const R: usize = 12;
    for b in 0..nb {
        let blk = w.add(b * Q6K_PANEL_BYTES);
        let mut isum = [_mm512_setzero_si512(); R];
        let x_b = xq.add(b * R * QK_K);
        for j in 0..16 {
            let mut dot = [_mm512_setzero_si512(); R];
            let w_j = blk.add(320 + j * 4 * 64);
            let x_j = x_b.add(16 * j);
            for v in 0..4 {
                let wv = _mm512_loadu_si512(w_j.add(v * 64) as *const __m512i);
                let xv = x_j.add(4 * v);
                dot[0] = dpbusd_bcst_off::<0>(dot[0], wv, xv);
                dot[1] = dpbusd_bcst_off::<256>(dot[1], wv, xv);
                dot[2] = dpbusd_bcst_off::<512>(dot[2], wv, xv);
                dot[3] = dpbusd_bcst_off::<768>(dot[3], wv, xv);
                dot[4] = dpbusd_bcst_off::<1024>(dot[4], wv, xv);
                dot[5] = dpbusd_bcst_off::<1280>(dot[5], wv, xv);
                dot[6] = dpbusd_bcst_off::<1536>(dot[6], wv, xv);
                dot[7] = dpbusd_bcst_off::<1792>(dot[7], wv, xv);
                dot[8] = dpbusd_bcst_off::<2048>(dot[8], wv, xv);
                dot[9] = dpbusd_bcst_off::<2304>(dot[9], wv, xv);
                dot[10] = dpbusd_bcst_off::<2560>(dot[10], wv, xv);
                dot[11] = dpbusd_bcst_off::<2816>(dot[11], wv, xv);
            }
            let sc = _mm512_cvtepi8_epi32(_mm_loadu_si128(blk.add(64 + j * 16) as *const __m128i));
            for r in 0..R {
                let off = _mm512_set1_epi32(32 * *xs.add((b * R + r) * 16 + j));
                isum[r] = _mm512_add_epi32(isum[r], _mm512_mullo_epi32(_mm512_sub_epi32(dot[r], off), sc));
            }
        }
        let dv = _mm512_loadu_ps(blk as *const f32);
        for r in 0..R {
            let dl = _mm512_mul_ps(dv, _mm512_set1_ps(*xd.add(b * R + r)));
            let acc = _mm512_loadu_ps(y.add(16 * r));
            _mm512_storeu_ps(y.add(16 * r), _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[r]), dl, acc));
        }
    }
}

fn matvec4_q6k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q6K_PANEL_BYTES) == 0, "matvec4_q6k: shapes");
    let nb = w.len() / (4 * Q6K_PANEL_BYTES);
    assert!(xq.len() == nb * QK_K && xd.len() == nb && xs.len() == nb * 16 && y.len() == 4 * PANEL, "matvec4_q6k: shapes");
    unsafe { matvec4_q6k_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn matvec4_q6k_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let plen = nb * Q6K_PANEL_BYTES;
    let mut accf = [_mm512_setzero_ps(); 4];
    for b in 0..nb {
        let blks = [
            w.add(b * Q6K_PANEL_BYTES),
            w.add(plen + b * Q6K_PANEL_BYTES),
            w.add(2 * plen + b * Q6K_PANEL_BYTES),
            w.add(3 * plen + b * Q6K_PANEL_BYTES),
        ];
        if b + 1 < nb {
            for p in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(blks[p].add(Q6K_PANEL_BYTES) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(blks[p].add(Q6K_PANEL_BYTES + 320) as *const i8);
            }
        }
        let mut isum = [_mm512_setzero_si512(); 4];
        let x_b = xq.add(b * QK_K);
        for j in 0..16 {
            let mut dot = [_mm512_setzero_si512(); 4];
            let x_j = x_b.add(16 * j);
            for v in 0..4 {
                let xv = x_j.add(4 * v);
                let off = 320 + (j * 4 + v) * 64;
                for p in 0..4 {
                    let wv = _mm512_loadu_si512(blks[p].add(off) as *const __m512i);
                    dot[p] = dpbusd_bcst_off::<0>(dot[p], wv, xv);
                }
            }
            let off = _mm512_set1_epi32(32 * *xs.add(b * 16 + j));
            for p in 0..4 {
                let sc = _mm512_cvtepi8_epi32(_mm_loadu_si128(blks[p].add(64 + j * 16) as *const __m128i));
                isum[p] = _mm512_add_epi32(isum[p], _mm512_mullo_epi32(_mm512_sub_epi32(dot[p], off), sc));
            }
        }
        let xdb = _mm512_set1_ps(*xd.add(b));
        for p in 0..4 {
            let dv = _mm512_loadu_ps(blks[p] as *const f32);
            accf[p] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[p]), _mm512_mul_ps(dv, xdb), accf[p]);
        }
    }
    for p in 0..4 {
        _mm512_storeu_ps(y.add(16 * p), accf[p]);
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    unsafe { dot_k(a.as_ptr(), b.as_ptr(), n) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn dot_k(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut s0 = _mm512_setzero_ps();
    let mut s1 = _mm512_setzero_ps();
    let mut i = 0;
    while i + 32 <= n {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i + 16)), _mm512_loadu_ps(b.add(i + 16)), s1);
        i += 32;
    }
    if i + 16 <= n {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), s0);
        i += 16;
    }
    if i < n {
        let m: __mmask16 = (1u32 << (n - i)) as u16 - 1;
        s1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a.add(i)), _mm512_maskz_loadu_ps(m, b.add(i)), s1);
    }
    _mm512_reduce_add_ps(_mm512_add_ps(s0, s1))
}

fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    unsafe { axpy_k(a, x.as_ptr(), y.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn axpy_k(a: f32, x: *const f32, y: *mut f32, n: usize) {
    let av = _mm512_set1_ps(a);
    let mut i = 0;
    while i + 16 <= n {
        _mm512_storeu_ps(y.add(i), _mm512_fmadd_ps(av, _mm512_loadu_ps(x.add(i)), _mm512_loadu_ps(y.add(i))));
        i += 16;
    }
    if i < n {
        let m: __mmask16 = (1u32 << (n - i)) as u16 - 1;
        let r = _mm512_fmadd_ps(av, _mm512_maskz_loadu_ps(m, x.add(i)), _mm512_maskz_loadu_ps(m, y.add(i)));
        _mm512_mask_storeu_ps(y.add(i), m, r);
    }
}

// ------------------------------------------------------- element-wise, exact

/// The scalar `kernels::exp`, lane by lane, with the same operations in the
/// same order (no fusing), so it agrees with it to the bit.
#[inline(always)]
unsafe fn exp16(x: __m512) -> __m512 {
    // min/max return their second operand on a NaN: x goes second, so a
    // NaN stays NaN as in the scalar version.
    let x = _mm512_max_ps(_mm512_set1_ps(-87.0), _mm512_min_ps(_mm512_set1_ps(88.0), x));
    let t = _mm512_add_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.442_695)), _mm512_set1_ps(12_582_912.0));
    let n = _mm512_sub_ps(t, _mm512_set1_ps(12_582_912.0));
    let r = _mm512_sub_ps(_mm512_sub_ps(x, _mm512_mul_ps(n, _mm512_set1_ps(0.693_145_75))), _mm512_mul_ps(n, _mm512_set1_ps(1.428_606_8e-6)));
    let c = |v: f32| _mm512_set1_ps(v);
    let mut p = _mm512_add_ps(c(0.008_333_334), _mm512_mul_ps(r, c(0.001_388_888_9)));
    p = _mm512_add_ps(c(0.041_666_668), _mm512_mul_ps(r, p));
    p = _mm512_add_ps(c(0.166_666_67), _mm512_mul_ps(r, p));
    p = _mm512_add_ps(c(0.5), _mm512_mul_ps(r, p));
    p = _mm512_add_ps(c(1.0), _mm512_mul_ps(r, p));
    p = _mm512_add_ps(c(1.0), _mm512_mul_ps(r, p));
    let bits = _mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_cvttps_epi32(n), _mm512_set1_epi32(127)));
    _mm512_mul_ps(p, _mm512_castsi512_ps(bits))
}

#[inline(always)]
unsafe fn silu16(x: __m512) -> __m512 {
    _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0), exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))))
}

#[inline(always)]
unsafe fn sigmoid16(x: __m512) -> __m512 {
    _mm512_div_ps(_mm512_set1_ps(1.0), _mm512_add_ps(_mm512_set1_ps(1.0), exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))))
}

#[inline(always)]
fn mask(n: usize) -> __mmask16 {
    if n >= 16 {
        0xffff
    } else {
        ((1u32 << n) - 1) as u16
    }
}

#[inline(always)]
unsafe fn gelu16(x: __m512) -> __m512 {
    use voxasr_core::kernels::{GELU_A, GELU_C2};
    let c = |v: f32| _mm512_set1_ps(v);
    let t = _mm512_mul_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(_mm512_mul_ps(x, x), c(GELU_A)), c(1.0)), x), c(GELU_C2));
    _mm512_div_ps(x, _mm512_add_ps(c(1.0), exp16(_mm512_sub_ps(_mm512_setzero_ps(), t))))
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
    unsafe { epilogue_k(src.as_ptr(), bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()), a, accumulate, dst.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn epilogue_k(src: *const f32, bias: *const f32, act: u32, accumulate: f32, dst: *mut f32, n: usize) {
    let acc = _mm512_set1_ps(accumulate);
    let mut i = 0;
    while i < n {
        let m = mask(n - i);
        let mut v = _mm512_maskz_loadu_ps(m, src.add(i));
        if !bias.is_null() {
            v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(m, bias.add(i)));
        }
        v = match act {
            1 => _mm512_max_ps(v, _mm512_setzero_ps()),
            2 => silu16(v),
            3 => sigmoid16(v),
            4 => gelu16(v),
            _ => v,
        };
        if accumulate != 0.0 {
            v = _mm512_add_ps(_mm512_maskz_loadu_ps(m, dst.add(i)), _mm512_mul_ps(acc, v));
        }
        _mm512_mask_storeu_ps(dst.add(i), m, v);
        i += 16;
    }
}

fn glu(a: &[f32], g: &[f32], out: &mut [f32]) {
    let n = out.len();
    assert!(a.len() >= n && g.len() >= n, "glu: shapes");
    unsafe { glu_k(a.as_ptr(), g.as_ptr(), out.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn glu_k(a: *const f32, g: *const f32, out: *mut f32, n: usize) {
    let mut i = 0;
    while i < n {
        let m = mask(n - i);
        let v = _mm512_mul_ps(_mm512_maskz_loadu_ps(m, a.add(i)), sigmoid16(_mm512_maskz_loadu_ps(m, g.add(i))));
        _mm512_mask_storeu_ps(out.add(i), m, v);
        i += 16;
    }
}

fn bn_silu(y: &mut [f32], scale: &[f32], shift: &[f32]) {
    let n = y.len();
    assert!(scale.len() >= n && shift.len() >= n, "bn_silu: shapes");
    unsafe { bn_silu_k(y.as_mut_ptr(), scale.as_ptr(), shift.as_ptr(), n) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn bn_silu_k(y: *mut f32, scale: *const f32, shift: *const f32, n: usize) {
    let mut i = 0;
    while i < n {
        let m = mask(n - i);
        let v = _mm512_add_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(m, y.add(i)), _mm512_maskz_loadu_ps(m, scale.add(i))), _mm512_maskz_loadu_ps(m, shift.add(i)));
        _mm512_mask_storeu_ps(y.add(i), m, silu16(v));
        i += 16;
    }
}

fn exp_sum(x: &mut [f32], m: f32) -> f32 {
    unsafe { exp_sum_k(x.as_mut_ptr(), x.len(), m) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn exp_sum_k(x: *mut f32, n: usize, mx: f32) -> f32 {
    let mv = _mm512_set1_ps(mx);
    let mut s = _mm512_setzero_ps();
    let mut i = 0;
    while i < n {
        let m = mask(n - i);
        let e = exp16(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, x.add(i)), mv));
        let e = _mm512_maskz_mov_ps(m, e);
        _mm512_mask_storeu_ps(x.add(i), m, e);
        s = _mm512_add_ps(s, e);
        i += 16;
    }
    _mm512_reduce_add_ps(s)
}

fn mul_acc(a: &[f32], b: &[f32], y: &mut [f32]) {
    let n = y.len().min(a.len()).min(b.len());
    unsafe { mul_acc_k(a.as_ptr(), b.as_ptr(), y.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn mul_acc_k(a: *const f32, b: *const f32, y: *mut f32, n: usize) {
    let mut i = 0;
    while i < n {
        let m = mask(n - i);
        let r = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a.add(i)), _mm512_maskz_loadu_ps(m, b.add(i)), _mm512_maskz_loadu_ps(m, y.add(i)));
        _mm512_mask_storeu_ps(y.add(i), m, r);
        i += 16;
    }
}

fn layer_norm(x: &[f32], gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    let n = out.len();
    assert!(x.len() >= n && gamma.len() >= n && beta.len() >= n, "layer_norm: shapes");
    unsafe { layer_norm_k(x.as_ptr(), gamma.as_ptr(), beta.as_ptr(), eps, out.as_mut_ptr(), n) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn layer_norm_k(x: *const f32, g: *const f32, b: *const f32, eps: f32, out: *mut f32, n: usize) {
    let mut s = _mm512_setzero_ps();
    let mut i = 0;
    while i < n {
        s = _mm512_add_ps(s, _mm512_maskz_loadu_ps(mask(n - i), x.add(i)));
        i += 16;
    }
    let mean = _mm512_reduce_add_ps(s) / n as f32;
    let mv = _mm512_set1_ps(mean);
    let mut v = _mm512_setzero_ps();
    i = 0;
    while i < n {
        let m = mask(n - i);
        let d = _mm512_maskz_mov_ps(m, _mm512_sub_ps(_mm512_maskz_loadu_ps(m, x.add(i)), mv));
        v = _mm512_add_ps(v, _mm512_mul_ps(d, d));
        i += 16;
    }
    let var = _mm512_reduce_add_ps(v) / n as f32;
    let inv = _mm512_set1_ps(1.0 / (var + eps).sqrt());
    i = 0;
    while i < n {
        let m = mask(n - i);
        let d = _mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, x.add(i)), mv), inv);
        let r = _mm512_add_ps(_mm512_mul_ps(d, _mm512_maskz_loadu_ps(m, g.add(i))), _mm512_maskz_loadu_ps(m, b.add(i)));
        _mm512_mask_storeu_ps(out.add(i), m, r);
        i += 16;
    }
}
