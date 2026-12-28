//! Dedicated M=1 quantized matvec, Q8_K row quantization, and single-head
//! attention kernels for AVX-512 VNNI and AVX2+FMA.
//!
//! Each `matvec4_*` computes one activation row against four consecutive packed
//! panels (64 outputs), keeping the f32 accumulators in vector registers across
//! all `k`-blocks and sharing activation broadcasts across panels so decode
//! avoids the wasted rows of multi-row GEMM tiles. Every integer sum and f32
//! FMA matches `voxasr_core::kernels::PORTABLE` to the bit.

use std::arch::x86_64::*;
use voxasr_core::kernels::{PANEL, Q8_BLOCK_BYTES};
use voxasr_core::kquant::{Q4K_PANEL_BYTES, Q6K_PANEL_BYTES, QK_K};

/// Inline `vpdpbusd` wrapper (matches `avx512.rs` to avoid external-LLVM
/// stdarch signature mismatches).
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

pub(crate) fn avx512_matvec4_q8(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q8_BLOCK_BYTES) == 0, "matvec4_q8: shapes");
    let nb = w.len() / (4 * Q8_BLOCK_BYTES);
    assert!(xq.len() == nb * 32 && xd.len() == nb && y.len() == 4 * PANEL, "matvec4_q8: shapes");
    unsafe { avx512_matvec4_q8_k(xq.as_ptr(), xd.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn avx512_matvec4_q8_k(xq: *const u8, xd: *const f32, w: *const u8, nb: usize, y: *mut f32) {
    let ps = nb * Q8_BLOCK_BYTES;
    let mut accf = [_mm512_setzero_ps(); 4];
    let flip = _mm512_set1_epi8(-128);
    for b in 0..nb {
        let blks = [
            w.add(b * Q8_BLOCK_BYTES),
            w.add(ps + b * Q8_BLOCK_BYTES),
            w.add(2 * ps + b * Q8_BLOCK_BYTES),
            w.add(3 * ps + b * Q8_BLOCK_BYTES),
        ];
        if b + 1 < nb {
            for p in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(blks[p].add(Q8_BLOCK_BYTES) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(blks[p].add(Q8_BLOCK_BYTES + 128) as *const i8);
            }
        }
        let mut acc = [_mm512_setzero_si512(); 4];
        for g in 0..8 {
            let xb = _mm512_xor_si512(_mm512_set1_epi32(std::ptr::read_unaligned(xq.add(b * 32 + g * 4) as *const i32)), flip);
            for p in 0..4 {
                let wv = _mm512_loadu_si512(blks[p].add(128 + g * 64) as *const __m512i);
                acc[p] = dpbusd_epi32(acc[p], xb, wv);
            }
        }
        let xdr = _mm512_set1_ps(*xd.add(b));
        for p in 0..4 {
            let sc = _mm512_loadu_ps(blks[p] as *const f32);
            let corr = _mm512_loadu_si512(blks[p].add(64) as *const __m512i);
            let s = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[p], corr));
            accf[p] = _mm512_fmadd_ps(s, _mm512_mul_ps(sc, xdr), accf[p]);
        }
    }
    for p in 0..4 {
        _mm512_storeu_ps(y.add(16 * p), accf[p]);
    }
}

pub(crate) fn avx512_matvec4_q4k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q4K_PANEL_BYTES) == 0, "matvec4_q4k: shapes");
    let nb = w.len() / (4 * Q4K_PANEL_BYTES);
    assert!(xq.len() == nb * QK_K && xd.len() == nb && xs.len() == nb * 16 && y.len() == 4 * PANEL, "matvec4_q4k: shapes");
    unsafe { avx512_matvec4_q4k_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn avx512_matvec4_q4k_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let ps = nb * Q4K_PANEL_BYTES;
    let m4 = _mm512_set1_epi8(0x0f);
    let sign = _mm512_set1_ps(-0.0);
    let mut accf = [_mm512_setzero_ps(); 4];
    for b in 0..nb {
        let blks = [
            w.add(b * Q4K_PANEL_BYTES),
            w.add(ps + b * Q4K_PANEL_BYTES),
            w.add(2 * ps + b * Q4K_PANEL_BYTES),
            w.add(3 * ps + b * Q4K_PANEL_BYTES),
        ];
        let mut isum = [_mm512_setzero_si512(); 4];
        let mut msum = [_mm512_setzero_si512(); 4];
        let sb = xs.add(b * 16);
        for j in 0..8 {
            let mut dot_lo = [_mm512_setzero_si512(); 4];
            let mut dot_hi = [_mm512_setzero_si512(); 4];
            for v in 0..4 {
                let xr = xq.add(b * QK_K + 32 * j + 4 * v);
                let xl = _mm512_set1_epi32(std::ptr::read_unaligned(xr as *const i32));
                let xh = _mm512_set1_epi32(std::ptr::read_unaligned(xr.add(16) as *const i32));
                let off = 384 + (j * 4 + v) * 64;
                for p in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(blks[p].wrapping_add(off + 512) as *const i8);
                    let wv = _mm512_loadu_si512(blks[p].add(off) as *const __m512i);
                    let lo = _mm512_and_si512(wv, m4);
                    let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(wv), m4);
                    dot_lo[p] = dpbusd_epi32(dot_lo[p], lo, xl);
                    dot_hi[p] = dpbusd_epi32(dot_hi[p], hi, xh);
                }
            }
            let sp = _mm512_set1_epi32(*sb.add(2 * j) + *sb.add(2 * j + 1));
            for p in 0..4 {
                let dot = _mm512_add_epi32(dot_lo[p], dot_hi[p]);
                let sc = _mm512_cvtepu8_epi32(_mm_loadu_si128(blks[p].add(128 + j * 16) as *const __m128i));
                let mn = _mm512_cvtepu8_epi32(_mm_loadu_si128(blks[p].add(256 + j * 16) as *const __m128i));
                isum[p] = _mm512_add_epi32(isum[p], _mm512_mullo_epi32(dot, sc));
                msum[p] = _mm512_add_epi32(msum[p], _mm512_mullo_epi32(mn, sp));
            }
        }
        let xdr = _mm512_set1_ps(*xd.add(b));
        for p in 0..4 {
            let dl = _mm512_mul_ps(_mm512_loadu_ps(blks[p] as *const f32), xdr);
            let ml = _mm512_xor_ps(_mm512_mul_ps(_mm512_loadu_ps(blks[p].add(64) as *const f32), xdr), sign);
            accf[p] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[p]), dl, accf[p]);
            accf[p] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(msum[p]), ml, accf[p]);
        }
    }
    for p in 0..4 {
        _mm512_storeu_ps(y.add(16 * p), accf[p]);
    }
}

pub(crate) fn avx512_matvec4_q6k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q6K_PANEL_BYTES) == 0, "matvec4_q6k: shapes");
    let nb = w.len() / (4 * Q6K_PANEL_BYTES);
    assert!(xq.len() == nb * QK_K && xd.len() == nb && xs.len() == nb * 16 && y.len() == 4 * PANEL, "matvec4_q6k: shapes");
    unsafe { avx512_matvec4_q6k_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,avx2")]
unsafe fn avx512_matvec4_q6k_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let ps = nb * Q6K_PANEL_BYTES;
    let mut accf = [_mm512_setzero_ps(); 4];
    for b in 0..nb {
        let blks = [
            w.add(b * Q6K_PANEL_BYTES),
            w.add(ps + b * Q6K_PANEL_BYTES),
            w.add(2 * ps + b * Q6K_PANEL_BYTES),
            w.add(3 * ps + b * Q6K_PANEL_BYTES),
        ];
        let mut isum = [_mm512_setzero_si512(); 4];
        let sb = xs.add(b * 16);
        for j in 0..16 {
            let mut dot = [_mm512_setzero_si512(); 4];
            for v in 0..4 {
                let xv = _mm512_set1_epi32(std::ptr::read_unaligned(xq.add(b * QK_K + 16 * j + 4 * v) as *const i32));
                let off = 320 + (j * 4 + v) * 64;
                for p in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(blks[p].wrapping_add(off + 512) as *const i8);
                    let wv = _mm512_loadu_si512(blks[p].add(off) as *const __m512i);
                    dot[p] = dpbusd_epi32(dot[p], wv, xv);
                }
            }
            let off = _mm512_set1_epi32(32 * *sb.add(j));
            for p in 0..4 {
                let sc = _mm512_cvtepi8_epi32(_mm_loadu_si128(blks[p].add(64 + j * 16) as *const __m128i));
                isum[p] = _mm512_add_epi32(isum[p], _mm512_mullo_epi32(_mm512_sub_epi32(dot[p], off), sc));
            }
        }
        let xdr = _mm512_set1_ps(*xd.add(b));
        for p in 0..4 {
            let dl = _mm512_mul_ps(_mm512_loadu_ps(blks[p] as *const f32), xdr);
            accf[p] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[p]), dl, accf[p]);
        }
    }
    for p in 0..4 {
        _mm512_storeu_ps(y.add(16 * p), accf[p]);
    }
}

// --------------------------------------------------------------------- AVX2

#[inline(always)]
unsafe fn dot4(w: __m256i, x: __m256i, ones: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones)
}

pub(crate) fn avx2_matvec4_q8(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q8_BLOCK_BYTES) == 0, "matvec4_q8: shapes");
    let nb = w.len() / (4 * Q8_BLOCK_BYTES);
    assert!(xq.len() == nb * 32 && xd.len() == nb && y.len() == 4 * PANEL, "matvec4_q8: shapes");
    unsafe { avx2_matvec4_q8_k(xq.as_ptr(), xd.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_matvec4_q8_k(xq: *const u8, xd: *const f32, w: *const u8, nb: usize, y: *mut f32) {
    let ps = nb * Q8_BLOCK_BYTES;
    let ones = _mm256_set1_epi16(1);
    for p in 0..4 {
        let pw = w.add(p * ps);
        let mut accf0 = _mm256_setzero_ps();
        let mut accf1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = pw.add(b * Q8_BLOCK_BYTES);
            let sc0 = _mm256_loadu_ps(blk as *const f32);
            let sc1 = _mm256_loadu_ps((blk as *const f32).add(8));
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            for g in 0..8 {
                let xb = _mm256_set1_epi32(std::ptr::read_unaligned(xq.add(b * 32 + g * 4) as *const i32));
                let ax = _mm256_sign_epi8(xb, xb);
                let w0 = _mm256_loadu_si256(blk.add(128 + g * 64) as *const __m256i);
                let w1 = _mm256_loadu_si256(blk.add(128 + g * 64 + 32) as *const __m256i);
                acc0 = _mm256_add_epi32(acc0, dot4(ax, _mm256_sign_epi8(w0, xb), ones));
                acc1 = _mm256_add_epi32(acc1, dot4(ax, _mm256_sign_epi8(w1, xb), ones));
            }
            let d = _mm256_set1_ps(*xd.add(b));
            accf0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(sc0, d), accf0);
            accf1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(sc1, d), accf1);
        }
        _mm256_storeu_ps(y.add(16 * p), accf0);
        _mm256_storeu_ps(y.add(16 * p + 8), accf1);
    }
}

pub(crate) fn avx2_matvec4_q4k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q4K_PANEL_BYTES) == 0, "matvec4_q4k: shapes");
    let nb = w.len() / (4 * Q4K_PANEL_BYTES);
    assert!(xq.len() == nb * QK_K && xd.len() == nb && xs.len() == nb * 16 && y.len() == 4 * PANEL, "matvec4_q4k: shapes");
    unsafe { avx2_matvec4_q4k_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_matvec4_q4k_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let ps = nb * Q4K_PANEL_BYTES;
    let m4 = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let sign = _mm256_set1_ps(-0.0);
    for p in 0..4 {
        let pw = w.add(p * ps);
        let mut accf0 = _mm256_setzero_ps();
        let mut accf1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = pw.add(b * Q4K_PANEL_BYTES);
            let mut isum0 = _mm256_setzero_si256();
            let mut isum1 = _mm256_setzero_si256();
            let mut msum0 = _mm256_setzero_si256();
            let mut msum1 = _mm256_setzero_si256();
            let sb = xs.add(b * 16);
            for j in 0..8 {
                let mut dot0 = _mm256_setzero_si256();
                let mut dot1 = _mm256_setzero_si256();
                for v in 0..4 {
                    let xr = xq.add(b * QK_K + 32 * j + 4 * v);
                    let xl = _mm256_set1_epi32(std::ptr::read_unaligned(xr as *const i32));
                    let xh = _mm256_set1_epi32(std::ptr::read_unaligned(xr.add(16) as *const i32));
                    let off = 384 + (j * 4 + v) * 64;
                    let w0 = _mm256_loadu_si256(blk.add(off) as *const __m256i);
                    let w1 = _mm256_loadu_si256(blk.add(off + 32) as *const __m256i);
                    dot0 = _mm256_add_epi32(
                        dot0,
                        _mm256_add_epi32(
                            dot4(_mm256_and_si256(w0, m4), xl, ones),
                            dot4(_mm256_and_si256(_mm256_srli_epi16::<4>(w0), m4), xh, ones),
                        ),
                    );
                    dot1 = _mm256_add_epi32(
                        dot1,
                        _mm256_add_epi32(
                            dot4(_mm256_and_si256(w1, m4), xl, ones),
                            dot4(_mm256_and_si256(_mm256_srli_epi16::<4>(w1), m4), xh, ones),
                        ),
                    );
                }
                let sc0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.add(128 + j * 16) as *const __m128i));
                let sc1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.add(128 + j * 16 + 8) as *const __m128i));
                isum0 = _mm256_add_epi32(isum0, _mm256_mullo_epi32(dot0, sc0));
                isum1 = _mm256_add_epi32(isum1, _mm256_mullo_epi32(dot1, sc1));
                let sp = _mm256_set1_epi32(*sb.add(2 * j) + *sb.add(2 * j + 1));
                let mn0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.add(256 + j * 16) as *const __m128i));
                let mn1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.add(256 + j * 16 + 8) as *const __m128i));
                msum0 = _mm256_add_epi32(msum0, _mm256_mullo_epi32(mn0, sp));
                msum1 = _mm256_add_epi32(msum1, _mm256_mullo_epi32(mn1, sp));
            }
            let xdr = _mm256_set1_ps(*xd.add(b));
            let dl0 = _mm256_mul_ps(_mm256_loadu_ps(blk as *const f32), xdr);
            let dl1 = _mm256_mul_ps(_mm256_loadu_ps((blk as *const f32).add(8)), xdr);
            let ml0 = _mm256_xor_ps(_mm256_mul_ps(_mm256_loadu_ps(blk.add(64) as *const f32), xdr), sign);
            let ml1 = _mm256_xor_ps(_mm256_mul_ps(_mm256_loadu_ps((blk.add(64) as *const f32).add(8)), xdr), sign);
            accf0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), dl0, accf0);
            accf0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(msum0), ml0, accf0);
            accf1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), dl1, accf1);
            accf1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(msum1), ml1, accf1);
        }
        _mm256_storeu_ps(y.add(16 * p), accf0);
        _mm256_storeu_ps(y.add(16 * p + 8), accf1);
    }
}

pub(crate) fn avx2_matvec4_q6k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % (4 * Q6K_PANEL_BYTES) == 0, "matvec4_q6k: shapes");
    let nb = w.len() / (4 * Q6K_PANEL_BYTES);
    assert!(xq.len() == nb * QK_K && xd.len() == nb && xs.len() == nb * 16 && y.len() == 4 * PANEL, "matvec4_q6k: shapes");
    unsafe { avx2_matvec4_q6k_k(xq.as_ptr(), xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_matvec4_q6k_k(xq: *const u8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    let ps = nb * Q6K_PANEL_BYTES;
    let ones = _mm256_set1_epi16(1);
    for p in 0..4 {
        let pw = w.add(p * ps);
        let mut accf0 = _mm256_setzero_ps();
        let mut accf1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = pw.add(b * Q6K_PANEL_BYTES);
            let mut isum0 = _mm256_setzero_si256();
            let mut isum1 = _mm256_setzero_si256();
            let sb = xs.add(b * 16);
            for j in 0..16 {
                let mut dot0 = _mm256_setzero_si256();
                let mut dot1 = _mm256_setzero_si256();
                for v in 0..4 {
                    let xv = _mm256_set1_epi32(std::ptr::read_unaligned(xq.add(b * QK_K + 16 * j + 4 * v) as *const i32));
                    let off = 320 + (j * 4 + v) * 64;
                    let w0 = _mm256_loadu_si256(blk.add(off) as *const __m256i);
                    let w1 = _mm256_loadu_si256(blk.add(off + 32) as *const __m256i);
                    dot0 = _mm256_add_epi32(dot0, dot4(w0, xv, ones));
                    dot1 = _mm256_add_epi32(dot1, dot4(w1, xv, ones));
                }
                let off = _mm256_set1_epi32(32 * *sb.add(j));
                let sc0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(blk.add(64 + j * 16) as *const __m128i));
                let sc1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(blk.add(64 + j * 16 + 8) as *const __m128i));
                isum0 = _mm256_add_epi32(isum0, _mm256_mullo_epi32(_mm256_sub_epi32(dot0, off), sc0));
                isum1 = _mm256_add_epi32(isum1, _mm256_mullo_epi32(_mm256_sub_epi32(dot1, off), sc1));
            }
            let xdr = _mm256_set1_ps(*xd.add(b));
            let dl0 = _mm256_mul_ps(_mm256_loadu_ps(blk as *const f32), xdr);
            let dl1 = _mm256_mul_ps(_mm256_loadu_ps((blk as *const f32).add(8)), xdr);
            accf0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), dl0, accf0);
            accf1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), dl1, accf1);
        }
        _mm256_storeu_ps(y.add(16 * p), accf0);
        _mm256_storeu_ps(y.add(16 * p + 8), accf1);
    }
}

// ------------------------------------------------ AVX-512 Q8_K quantize & MHA

/// AVX-512 single-row Q8_K quantizer matching `kquant::quantize_row_q8k` bit
/// for bit (including first-tie selection for `max` and ties-to-even rounding).
pub(crate) fn avx512_quantize_row_q8k(x: &[f32], q: &mut [u8], d: &mut [f32], s: &mut [i32]) {
    let nb = x.len() / QK_K;
    assert!(x.len() == nb * QK_K && q.len() == nb * QK_K && d.len() == nb && s.len() == nb * 16, "quantize_row_q8k: shapes");
    unsafe { avx512_quantize_row_q8k_k(x.as_ptr(), nb, q.as_mut_ptr(), d.as_mut_ptr(), s.as_mut_ptr()) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn avx512_quantize_row_q8k_k(x: *const f32, nb: usize, q: *mut u8, d: *mut f32, s: *mut i32) {
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff_u32 as i32);
    let max127 = _mm512_set1_epi32(127);
    for b in 0..nb {
        let src = x.add(b * QK_K);
        let qo = q.add(b * QK_K);
        let so = s.add(b * 16);
        let mut vmax0 = _mm512_setzero_ps();
        let mut vmax1 = _mm512_setzero_ps();
        for g in (0..16).step_by(2) {
            let v0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(src.add(16 * g))), abs_mask));
            let v1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(src.add(16 * (g + 1)))), abs_mask));
            vmax0 = _mm512_max_ps(vmax0, v0);
            vmax1 = _mm512_max_ps(vmax1, v1);
        }
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
        if amax == 0.0 {
            std::ptr::write_bytes(qo, 0, QK_K);
            std::ptr::write_bytes(so, 0, 16);
            *d.add(b) = 0.0;
            continue;
        }
        // Find the first element with |x[i]| == amax (matches scalar loop's strict `>`).
        let vamax = _mm512_set1_ps(amax);
        let mut max_val = amax;
        for g in 0..16 {
            let v = _mm512_loadu_ps(src.add(16 * g));
            let va = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
            let m = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(va, vamax);
            if m != 0 {
                let lane = m.trailing_zeros() as usize;
                max_val = *src.add(16 * g + lane);
                break;
            }
        }
        let iscale = -127.0 / max_val;
        let viscale = _mm512_set1_ps(iscale);
        for g in 0..16 {
            let v = _mm512_mul_ps(viscale, _mm512_loadu_ps(src.add(16 * g)));
            // _mm512_cvtps_epi32 uses MXCSR round-to-nearest-even (matches round_ties_even).
            let iv = _mm512_min_epi32(_mm512_cvtps_epi32(v), max127);
            *so.add(g) = _mm512_reduce_add_epi32(iv);
            let b16 = _mm512_cvtepi32_epi8(iv);
            _mm_storeu_si128(qo.add(16 * g) as *mut __m128i, b16);
        }
        *d.add(b) = 1.0 / iscale;
    }
}

/// Fused AVX-512 single-head attention row for `dk == 128`: keeps `q[0..128]`
/// and `out[0..128]` in 8 ZMM registers across all `0..hi` keys, matching
/// `cpu::mha_row` bit for bit. Returns `false` for unsupported `dk`.
pub(crate) fn avx512_mha_row(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    stride: usize,
    off: usize,
    hi: usize,
    exp_sum: fn(&mut [f32], f32) -> f32,
    out: &mut [f32],
) -> bool {
    if q.len() != 128 || out.len() != 128 || hi == 0 {
        return false;
    }
    assert!(k.len() >= (hi - 1) * stride + off + 128 && v.len() >= (hi - 1) * stride + off + 128, "mha_row: shapes");
    let mut stack = [0.0f32; 512];
    let mut heap = Vec::new();
    let sc: &mut [f32] = if hi <= stack.len() {
        &mut stack[..hi]
    } else {
        heap.resize(hi, 0.0);
        &mut heap[..]
    };
    let mx = unsafe { avx512_mha_scores_128(q.as_ptr(), k.as_ptr().add(off), stride, hi, sc.as_mut_ptr()) };
    let total = exp_sum(sc, mx);
    unsafe { avx512_mha_accum_128(sc.as_ptr(), v.as_ptr().add(off), stride, hi, 1.0 / total, out.as_mut_ptr()) };
    true
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn avx512_mha_scores_128(q: *const f32, k: *const f32, stride: usize, hi: usize, sc: *mut f32) -> f32 {
    let qv = [
        _mm512_loadu_ps(q),
        _mm512_loadu_ps(q.add(16)),
        _mm512_loadu_ps(q.add(32)),
        _mm512_loadu_ps(q.add(48)),
        _mm512_loadu_ps(q.add(64)),
        _mm512_loadu_ps(q.add(80)),
        _mm512_loadu_ps(q.add(96)),
        _mm512_loadu_ps(q.add(112)),
    ];
    let scale = 1.0f32 / (128.0f32).sqrt();
    let mut mx = f32::NEG_INFINITY;
    for j in 0..hi {
        if j + 4 < hi {
            let kp_pf = k.add((j + 4) * stride);
            _mm_prefetch::<_MM_HINT_T0>(kp_pf as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(kp_pf.add(64) as *const i8);
        }
        let kp = k.add(j * stride);
        // Same 2-accumulator FMA order as avx512::dot_k for n == 128.
        let mut s0 = _mm512_mul_ps(qv[0], _mm512_loadu_ps(kp));
        let mut s1 = _mm512_mul_ps(qv[1], _mm512_loadu_ps(kp.add(16)));
        s0 = _mm512_fmadd_ps(qv[2], _mm512_loadu_ps(kp.add(32)), s0);
        s1 = _mm512_fmadd_ps(qv[3], _mm512_loadu_ps(kp.add(48)), s1);
        s0 = _mm512_fmadd_ps(qv[4], _mm512_loadu_ps(kp.add(64)), s0);
        s1 = _mm512_fmadd_ps(qv[5], _mm512_loadu_ps(kp.add(80)), s1);
        s0 = _mm512_fmadd_ps(qv[6], _mm512_loadu_ps(kp.add(96)), s0);
        s1 = _mm512_fmadd_ps(qv[7], _mm512_loadu_ps(kp.add(112)), s1);
        let s = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * scale;
        *sc.add(j) = s;
        if s > mx {
            mx = s;
        }
    }
    mx
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,avx2")]
unsafe fn avx512_mha_accum_128(sc: *const f32, v: *const f32, stride: usize, hi: usize, inv: f32, out: *mut f32) {
    let mut acc = [_mm512_setzero_ps(); 8];
    for j in 0..hi {
        if j + 4 < hi {
            let vp_pf = v.add((j + 4) * stride);
            _mm_prefetch::<_MM_HINT_T0>(vp_pf as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(vp_pf.add(64) as *const i8);
        }
        let vp = v.add(j * stride);
        let w = _mm512_set1_ps(*sc.add(j));
        for c in 0..8 {
            acc[c] = _mm512_fmadd_ps(w, _mm512_loadu_ps(vp.add(c * 16)), acc[c]);
        }
    }
    let vinv = _mm512_set1_ps(inv);
    for c in 0..8 {
        _mm512_storeu_ps(out.add(c * 16), _mm512_mul_ps(acc[c], vinv));
    }
}
