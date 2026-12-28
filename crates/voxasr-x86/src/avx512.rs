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
    q8_rows: 8,
    tile_q8,
    qk_rows: 8,
    tile_q4k,
    tile_q5k,
    tile_q6k,
    dot,
    axpy,
    epilogue,
    glu,
    bn_silu,
    exp_sum,
    mul_acc,
    layer_norm,
};

/// The VNNI-less variant differs only in `tile_q8`.
pub(crate) static SET_NO_VNNI: KernelSet = KernelSet { name: "avx512", q8_rows: 2, tile_q8: crate::avx2::tile_q8_pub, qk_rows: 2, tile_q4k: crate::avx2::tile_q4k_pub, tile_q5k: crate::avx2::tile_q5k_pub, tile_q6k: crate::avx2::tile_q6k_pub, ..SET };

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
    assert!(xq.len() == nb * 8 * 32 && xd.len() == nb * 8 && y.len() == 8 * PANEL, "tile_q8: shapes");
    unsafe { tile_q8_k(xq.as_ptr(), xd.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// Inline `vpdpbusd` wrapper: avoids a stdarch/LLVM intrinsic signature
/// mismatch on external-LLVM rustc toolchains (e.g. NixOS nixpkgs).
#[inline]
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn tile_q8_k(xq: *const u8, xd: *const f32, w: *const u8, nb: usize, y: *mut f32) {
    let mut accf = [_mm512_setzero_ps(); 8];
    for j in 0..8 {
        accf[j] = _mm512_loadu_ps(y.add(16 * j));
    }
    // vpdpbusd multiplies unsigned by signed bytes: the activations are
    // flipped to x + 128, and the block's 128 * sum(w) taken off again.
    let flip = _mm512_set1_epi8(-128);
    for b in 0..nb {
        let blk = w.add(b * Q8_BLOCK_BYTES);
        let sc = _mm512_loadu_ps(blk as *const f32);
        let corr = _mm512_loadu_si512(blk.add(64) as *const __m512i);
        let mut acc = [_mm512_setzero_si512(); 8];
        for g in 0..8 {
            let wv = _mm512_loadu_si512(blk.add(128 + g * 64) as *const __m512i);
            for j in 0..8 {
                let xb = _mm512_set1_epi32(std::ptr::read_unaligned(xq.add((b * 8 + j) * 32 + g * 4) as *const i32));
                acc[j] = dpbusd_epi32(acc[j], _mm512_xor_si512(xb, flip), wv);
            }
        }
        for j in 0..8 {
            let s = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[j], corr));
            let d = _mm512_mul_ps(sc, _mm512_set1_ps(*xd.add(b * 8 + j)));
            accf[j] = _mm512_fmadd_ps(s, d, accf[j]);
        }
    }
    for j in 0..8 {
        _mm512_storeu_ps(y.add(16 * j), accf[j]);
    }
}

fn qk_shapes(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &[f32], panel: usize, rows: usize) -> usize {
    assert!(w.len() % panel == 0, "tile_qk: shapes");
    let nb = w.len() / panel;
    assert!(xq.len() == nb * rows * QK_K && xd.len() == nb * rows && xs.len() == nb * rows * 16 && y.len() == rows * PANEL, "tile_qk: shapes");
    nb
}

fn tile_q4k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q4K_PANEL_BYTES, 8);
    unsafe { tile_q4k_k::<8>(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// See `kquant::tile_q4k_rows` for the contract: exact integer sums per
/// super-block, then the same two FMAs. vpdpbusd takes the weights' nibbles
/// as the unsigned operand and the activations as the signed one.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn tile_q4k_k<const R: usize>(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let m4 = _mm512_set1_epi8(0x0f);
    let sign = _mm512_set1_ps(-0.0);
    for b in 0..nb {
        let blk = w.add(b * Q4K_PANEL_BYTES);
        let mut isum = [_mm512_setzero_si512(); R];
        for j in 0..8 {
            let mut dot = [_mm512_setzero_si512(); R];
            for v in 0..4 {
                let wv = _mm512_loadu_si512(blk.add(384 + (j * 4 + v) * 64) as *const __m512i);
                let lo = _mm512_and_si512(wv, m4);
                let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(wv), m4);
                for r in 0..R {
                    let xr = xq.add((b * R + r) * QK_K + 32 * j + 4 * v);
                    let xl = _mm512_set1_epi32(std::ptr::read_unaligned(xr as *const i32));
                    let xh = _mm512_set1_epi32(std::ptr::read_unaligned(xr.add(16) as *const i32));
                    dot[r] = dpbusd_epi32(dot[r], lo, xl);
                    dot[r] = dpbusd_epi32(dot[r], hi, xh);
                }
            }
            let sc = _mm512_cvtepu8_epi32(_mm_loadu_si128(blk.add(128 + j * 16) as *const __m128i));
            for r in 0..R {
                isum[r] = _mm512_add_epi32(isum[r], _mm512_mullo_epi32(dot[r], sc));
            }
        }
        let dv = _mm512_loadu_ps(blk as *const f32);
        let mv = _mm512_loadu_ps(blk.add(64) as *const f32);
        for r in 0..R {
            let s = xs.add((b * R + r) * 16);
            let mut msum = _mm512_setzero_si512();
            for j in 0..8 {
                let mn = _mm512_cvtepu8_epi32(_mm_loadu_si128(blk.add(256 + j * 16) as *const __m128i));
                msum = _mm512_add_epi32(msum, _mm512_mullo_epi32(mn, _mm512_set1_epi32(*s.add(2 * j) + *s.add(2 * j + 1))));
            }
            let xdr = _mm512_set1_ps(*xd.add(b * R + r));
            let dl = _mm512_mul_ps(dv, xdr);
            let ml = _mm512_xor_ps(_mm512_mul_ps(mv, xdr), sign);
            let mut acc = _mm512_loadu_ps(y.add(16 * r));
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[r]), dl, acc);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(msum), ml, acc);
            _mm512_storeu_ps(y.add(16 * r), acc);
        }
    }
}

fn tile_q5k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q5K_PANEL_BYTES, 8);
    unsafe { tile_q5k_k::<8>(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// See `kquant::tile_q5k_rows`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn tile_q5k_k<const R: usize>(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let sign = _mm512_set1_ps(-0.0);
    for b in 0..nb {
        let blk = w.add(b * Q5K_PANEL_BYTES);
        let mut isum = [_mm512_setzero_si512(); R];
        for j in 0..8 {
            let mut dot = [_mm512_setzero_si512(); R];
            for v in 0..8 {
                let wv = _mm512_loadu_si512(blk.add(384 + (j * 8 + v) * 64) as *const __m512i);
                for r in 0..R {
                    let xr = xq.add((b * R + r) * QK_K + 32 * j + 4 * v);
                    dot[r] = dpbusd_epi32(dot[r], wv, _mm512_set1_epi32(std::ptr::read_unaligned(xr as *const i32)));
                }
            }
            let sc = _mm512_cvtepu8_epi32(_mm_loadu_si128(blk.add(128 + j * 16) as *const __m128i));
            for r in 0..R {
                isum[r] = _mm512_add_epi32(isum[r], _mm512_mullo_epi32(dot[r], sc));
            }
        }
        let dv = _mm512_loadu_ps(blk as *const f32);
        let mv = _mm512_loadu_ps(blk.add(64) as *const f32);
        for r in 0..R {
            let s = xs.add((b * R + r) * 16);
            let mut msum = _mm512_setzero_si512();
            for j in 0..8 {
                let mn = _mm512_cvtepu8_epi32(_mm_loadu_si128(blk.add(256 + j * 16) as *const __m128i));
                msum = _mm512_add_epi32(msum, _mm512_mullo_epi32(mn, _mm512_set1_epi32(*s.add(2 * j) + *s.add(2 * j + 1))));
            }
            let xdr = _mm512_set1_ps(*xd.add(b * R + r));
            let dl = _mm512_mul_ps(dv, xdr);
            let ml = _mm512_xor_ps(_mm512_mul_ps(mv, xdr), sign);
            let mut acc = _mm512_loadu_ps(y.add(16 * r));
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[r]), dl, acc);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(msum), ml, acc);
            _mm512_storeu_ps(y.add(16 * r), acc);
        }
    }
}

fn tile_q6k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q6K_PANEL_BYTES, 8);
    unsafe { tile_q6k_k::<8>(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// See `kquant::tile_q6k_rows`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn tile_q6k_k<const R: usize>(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    for b in 0..nb {
        let blk = w.add(b * Q6K_PANEL_BYTES);
        let mut isum = [_mm512_setzero_si512(); R];
        for j in 0..16 {
            let mut dot = [_mm512_setzero_si512(); R];
            for v in 0..4 {
                let wv = _mm512_loadu_si512(blk.add(320 + (j * 4 + v) * 64) as *const __m512i);
                for r in 0..R {
                    let xr = xq.add((b * R + r) * QK_K + 16 * j + 4 * v);
                    dot[r] = dpbusd_epi32(dot[r], wv, _mm512_set1_epi32(std::ptr::read_unaligned(xr as *const i32)));
                }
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
