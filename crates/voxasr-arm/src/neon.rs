//! The baseline AArch64 kernel set: Advanced SIMD (NEON) as every ARMv8-A
//! processor has it, so it runs on a Cortex-A72 as well as on Oryon.
//!
//! Thirty-two 128-bit registers set the shapes: a 6x16 tile (24
//! accumulators, four weight vectors, the six activations in two registers
//! read by lane), a one-row matvec over four panels (16 accumulators), and
//! int8 tiles built on `smull`/`sadalp` (8-bit products widened to 16 bits,
//! then added pairwise into 32 bits), which keep every integer sum exact.
//!
//! Every product kernel is the portable set's FMA chain, element by element
//! and in `k` order (`fmla` is fused, as the portable set's multiply-add is
//! on AArch64), so the products and the element-wise kernels agree with
//! `voxasr_core::kernels::PORTABLE` to the bit. `dot`, `exp_sum` and
//! `layer_norm` sum in eight lanes, in the AVX2 set's order.
//!
//! Binary16 weights are widened with `fcvtl`/`fcvtl2` (base ARMv8, exact for
//! every finite value and subnormal). Rust's f16 vector types are unstable,
//! so the two instructions are inline assembly.

use core::arch::aarch64::*;
use core::arch::asm;
use voxasr_core::kernels::{f16_to_f32, KernelSet, PANEL, Q8_BLOCK_BYTES};
use voxasr_core::kquant::{Q4K_PANEL_BYTES, Q5K_PANEL_BYTES, Q6K_PANEL_BYTES, QK_K};
use voxasr_core::ops::Act;

pub(crate) static SET: KernelSet = KernelSet {
    name: "neon",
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
    q8_rows: 2,
    tile_q8,
    matvec4_q8: voxasr_core::kernels::PORTABLE.matvec4_q8,
    quantize_rows_q8: voxasr_core::kernels::PORTABLE.quantize_rows_q8,
    qk_rows: 2,
    tile_q4k,
    tile_q5k,
    tile_q6k,
    matvec4_q4k: voxasr_core::kernels::PORTABLE.matvec4_q4k,
    matvec4_q5k: voxasr_core::kernels::PORTABLE.matvec4_q5k,
    matvec4_q6k: voxasr_core::kernels::PORTABLE.matvec4_q6k,
    quantize_rows_q8k: voxasr_core::kernels::PORTABLE.quantize_rows_q8k,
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

// ---------------------------------------------------------------- helpers

/// Eight binary16 values at `p` widened to f32, exactly (`fcvtl`, `fcvtl2`).
#[inline(always)]
pub(crate) unsafe fn widen8(p: *const u16) -> (float32x4_t, float32x4_t) {
    let v = vld1q_u16(p);
    let lo: float32x4_t;
    let hi: float32x4_t;
    asm!(
        "fcvtl {lo:v}.4s, {v:v}.4h",
        "fcvtl2 {hi:v}.4s, {v:v}.8h",
        v = in(vreg) v,
        lo = out(vreg) lo,
        hi = out(vreg) hi,
        options(pure, nomem, nostack, preserves_flags)
    );
    (lo, hi)
}

/// Sixteen binary16 weights (one panel row) widened: four vectors.
#[inline(always)]
unsafe fn widen16(p: *const u16) -> [float32x4_t; 4] {
    let (a, b) = widen8(p);
    let (c, d) = widen8(p.add(8));
    [a, b, c, d]
}

#[inline(always)]
unsafe fn load16(p: *const f32) -> [float32x4_t; 4] {
    [vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))]
}

#[inline(always)]
unsafe fn store16(p: *mut f32, v: [float32x4_t; 4]) {
    vst1q_f32(p, v[0]);
    vst1q_f32(p.add(4), v[1]);
    vst1q_f32(p.add(8), v[2]);
    vst1q_f32(p.add(12), v[3]);
}

/// Sixteen int8 weights times their sixteen scales: exact in f32, as
/// `gguf::to_f32` dequantizes (8 by 11 significant bits).
#[inline(always)]
unsafe fn dequant16(q: *const i8, d: *const f32) -> [float32x4_t; 4] {
    let v = vld1q_s8(q);
    let l = vmovl_s8(vget_low_s8(v));
    let h = vmovl_high_s8(v);
    [
        vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l))), vld1q_f32(d)),
        vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(l)), vld1q_f32(d.add(4))),
        vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))), vld1q_f32(d.add(8))),
        vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(h)), vld1q_f32(d.add(12))),
    ]
}

/// One step of a six-row tile: row `j` of `a` (four vectors) += `w` times
/// activation `j`, rows 0..4 from lanes of `xa` and rows 4, 5 from `xb`.
macro_rules! fma6 {
    ($a:ident, $w:expr, $xa:expr, $xb:expr) => {
        for q in 0..4 {
            $a[0][q] = vfmaq_laneq_f32::<0>($a[0][q], $w[q], $xa);
            $a[1][q] = vfmaq_laneq_f32::<1>($a[1][q], $w[q], $xa);
            $a[2][q] = vfmaq_laneq_f32::<2>($a[2][q], $w[q], $xa);
            $a[3][q] = vfmaq_laneq_f32::<3>($a[3][q], $w[q], $xa);
            $a[4][q] = vfmaq_lane_f32::<0>($a[4][q], $w[q], $xb);
            $a[5][q] = vfmaq_lane_f32::<1>($a[5][q], $w[q], $xb);
        }
    };
}

// ------------------------------------------------------------- f32 products

fn tile_f16(x: &[f32], w: &[u16], y: &mut [f32]) {
    assert!(w.len() % PANEL == 0 && x.len() * 16 == w.len() * 6 && y.len() == 6 * PANEL, "tile_f16: shapes");
    unsafe { tile_f16_k(x.as_ptr(), w.as_ptr(), w.len() / PANEL, y.as_mut_ptr()) }
}

unsafe fn tile_f16_k(x: *const f32, w: *const u16, k: usize, y: *mut f32) {
    let mut a = [[vdupq_n_f32(0.0); 4]; 6];
    for j in 0..6 {
        a[j] = load16(y.add(16 * j));
    }
    for c in 0..k {
        let wv = widen16(w.add(c * PANEL));
        let xa = vld1q_f32(x.add(c * 6));
        let xb = vld1_f32(x.add(c * 6 + 4));
        fma6!(a, wv, xa, xb);
    }
    for j in 0..6 {
        store16(y.add(16 * j), a[j]);
    }
}

fn block_f32(x: &[f32], w: &[f32], y: &mut [f32]) {
    assert!(w.len() % PANEL == 0 && x.len() * 16 == w.len() * 6 && y.len() == 6 * PANEL, "block_f32: shapes");
    unsafe { block_f32_k(x.as_ptr(), w.as_ptr(), w.len() / PANEL, y.as_mut_ptr()) }
}

unsafe fn block_f32_k(x: *const f32, w: *const f32, k: usize, y: *mut f32) {
    let mut a = [[vdupq_n_f32(0.0); 4]; 6];
    for j in 0..6 {
        a[j] = load16(y.add(16 * j));
    }
    for c in 0..k {
        let wv = load16(w.add(c * PANEL));
        let xa = vld1q_f32(x.add(c * 6));
        let xb = vld1_f32(x.add(c * 6 + 4));
        fma6!(a, wv, xa, xb);
    }
    for j in 0..6 {
        store16(y.add(16 * j), a[j]);
    }
}

fn matvec4_f32(x: &[f32], w: &[f32], y: &mut [f32]) {
    assert!(w.len() == 4 * x.len() * PANEL && y.len() == 4 * PANEL, "matvec4: shapes");
    unsafe { matvec4_k(x.as_ptr(), w.as_ptr(), x.len(), y.as_mut_ptr()) }
}

unsafe fn matvec4_k(x: *const f32, w: *const f32, k: usize, y: *mut f32) {
    let mut a = [[vdupq_n_f32(0.0); 4]; 4];
    let ps = k * PANEL;
    for c in 0..k {
        let s = *x.add(c);
        for p in 0..4 {
            let wv = load16(w.add(p * ps + c * PANEL));
            for q in 0..4 {
                a[p][q] = vfmaq_n_f32(a[p][q], wv[q], s);
            }
        }
    }
    for p in 0..4 {
        store16(y.add(p * PANEL), a[p]);
    }
}

fn matvec4_f16(x: &[f32], w: &[u16], y: &mut [f32]) {
    assert!(w.len() == 4 * x.len() * PANEL && y.len() == 4 * PANEL, "matvec4: shapes");
    unsafe { matvec4_f16_k(x.as_ptr(), w.as_ptr(), x.len(), y.as_mut_ptr()) }
}

/// `matvec4_k` with the weights widened in registers.
unsafe fn matvec4_f16_k(x: *const f32, w: *const u16, k: usize, y: *mut f32) {
    let mut a = [[vdupq_n_f32(0.0); 4]; 4];
    let ps = k * PANEL;
    for c in 0..k {
        let s = *x.add(c);
        for p in 0..4 {
            let wv = widen16(w.add(p * ps + c * PANEL));
            for q in 0..4 {
                a[p][q] = vfmaq_n_f32(a[p][q], wv[q], s);
            }
        }
    }
    for p in 0..4 {
        store16(y.add(p * PANEL), a[p]);
    }
}

fn matvec4_q8w(x: &[f32], q: &[i8], d: &[f32], y: &mut [f32]) {
    let k = x.len();
    assert!(k % 32 == 0 && q.len() == 4 * k * PANEL && d.len() == 4 * (k / 32) * PANEL && y.len() == 4 * PANEL, "matvec4_q8w: shapes");
    unsafe { matvec4_q8w_k(x.as_ptr(), q.as_ptr(), d.as_ptr(), k, y.as_mut_ptr()) }
}

unsafe fn matvec4_q8w_k(x: *const f32, q: *const i8, d: *const f32, k: usize, y: *mut f32) {
    let mut a = [[vdupq_n_f32(0.0); 4]; 4];
    let (qs, ds) = (k * PANEL, (k / 32) * PANEL);
    for c in 0..k {
        let s = *x.add(c);
        for p in 0..4 {
            let wv = dequant16(q.add(p * qs + c * PANEL), d.add(p * ds + (c / 32) * PANEL));
            for r in 0..4 {
                a[p][r] = vfmaq_n_f32(a[p][r], wv[r], s);
            }
        }
    }
    for p in 0..4 {
        store16(y.add(p * PANEL), a[p]);
    }
}

fn tile_q8w(x: &[f32], q: &[i8], d: &[f32], y: &mut [f32]) {
    let k = q.len() / PANEL;
    assert!(k % 32 == 0 && q.len() == k * PANEL && d.len() == (k / 32) * PANEL && x.len() == 6 * k && y.len() == 6 * PANEL, "tile_q8w: shapes");
    unsafe { tile_q8w_k(x.as_ptr(), q.as_ptr(), d.as_ptr(), k, y.as_mut_ptr()) }
}

unsafe fn tile_q8w_k(x: *const f32, q: *const i8, d: *const f32, k: usize, y: *mut f32) {
    let mut a = [[vdupq_n_f32(0.0); 4]; 6];
    for j in 0..6 {
        a[j] = load16(y.add(16 * j));
    }
    for c in 0..k {
        let wv = dequant16(q.add(c * PANEL), d.add((c / 32) * PANEL));
        let xa = vld1q_f32(x.add(c * 6));
        let xb = vld1_f32(x.add(c * 6 + 4));
        fma6!(a, wv, xa, xb);
    }
    for j in 0..6 {
        store16(y.add(16 * j), a[j]);
    }
}

fn widen(src: &[u16], dst: &mut [f32]) {
    assert!(src.len() == dst.len(), "widen: lengths differ");
    let n = src.len() / 8 * 8;
    unsafe {
        let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i < n {
            let (lo, hi) = widen8(s.add(i));
            vst1q_f32(d.add(i), lo);
            vst1q_f32(d.add(i + 4), hi);
            i += 8;
        }
    }
    for i in n..src.len() {
        dst[i] = f16_to_f32(src[i]);
    }
}

// ------------------------------------------------------------- int8 products

fn tile_q8(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % Q8_BLOCK_BYTES == 0, "tile_q8: shapes");
    let nb = w.len() / Q8_BLOCK_BYTES;
    assert!(xq.len() == nb * 2 * 32 && xd.len() == nb * 2 && y.len() == 2 * PANEL, "tile_q8: shapes");
    unsafe { tile_q8_k(xq.as_ptr() as *const i8, xd.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// Four int8 activations (lane `L` of `x`, as 32 bits) repeated four times.
macro_rules! dup4 {
    ($x:expr, $l:literal) => {
        vreinterpretq_s8_s32(vdupq_laneq_s32::<$l>(vreinterpretq_s32_s8($x)))
    };
}

/// The Q8 panel block's int8 weights for group `g` (four `k`) are
/// `[16 columns][4]`: four vectors of four columns. Per group and row the
/// activations' four bytes are repeated per column, `smull` gives 16-bit
/// products (|p| <= 2^14) and `sadalp` adds them in pairs into 32 bits, so
/// each column ends as two partial sums that one `addp` folds. Exact.
unsafe fn tile_q8_k(xq: *const i8, xd: *const f32, w: *const u8, nb: usize, y: *mut f32) {
    const R: usize = 2;
    let mut yacc = [[vdupq_n_f32(0.0); 4]; R];
    for r in 0..R {
        yacc[r] = load16(y.add(16 * r));
    }
    for b in 0..nb {
        let blk = w.add(b * Q8_BLOCK_BYTES);
        let mut pa = [[vdupq_n_s32(0); 8]; R];
        let mut xr = [[vdupq_n_s8(0); 2]; R];
        for r in 0..R {
            let row = xq.add((b * R + r) * 32);
            xr[r] = [vld1q_s8(row), vld1q_s8(row.add(16))];
        }
        macro_rules! group {
            ($g:literal, $h:literal, $l:literal) => {
                let wg = blk.add(128 + $g * 64) as *const i8;
                let wv = [vld1q_s8(wg), vld1q_s8(wg.add(16)), vld1q_s8(wg.add(32)), vld1q_s8(wg.add(48))];
                for r in 0..R {
                    let xv = dup4!(xr[r][$h], $l);
                    for q in 0..4 {
                        pa[r][2 * q] = vpadalq_s16(pa[r][2 * q], vmull_s8(vget_low_s8(wv[q]), vget_low_s8(xv)));
                        pa[r][2 * q + 1] = vpadalq_s16(pa[r][2 * q + 1], vmull_high_s8(wv[q], xv));
                    }
                }
            };
        }
        group!(0, 0, 0);
        group!(1, 0, 1);
        group!(2, 0, 2);
        group!(3, 0, 3);
        group!(4, 1, 0);
        group!(5, 1, 1);
        group!(6, 1, 2);
        group!(7, 1, 3);
        let sc = blk as *const f32;
        for r in 0..R {
            let d = *xd.add(b * R + r);
            for q in 0..4 {
                let s = vpaddq_s32(pa[r][2 * q], pa[r][2 * q + 1]);
                yacc[r][q] = vfmaq_f32(yacc[r][q], vcvtq_f32_s32(s), vmulq_n_f32(vld1q_f32(sc.add(4 * q)), d));
            }
        }
    }
    for r in 0..R {
        store16(y.add(16 * r), yacc[r]);
    }
}

pub(crate) fn qk_shapes(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &[f32], panel: usize, rows: usize) -> usize {
    assert!(w.len() % panel == 0, "tile_qk: shapes");
    let nb = w.len() / panel;
    assert!(xq.len() == nb * rows * QK_K && xd.len() == nb * rows && xs.len() == nb * rows * 16 && y.len() == rows * PANEL, "tile_qk: shapes");
    nb
}

/// Four u8 values at `p` (scales or mins of four columns) as i32 lanes.
#[inline(always)]
pub(crate) unsafe fn u8x4(p: *const u8) -> int32x4_t {
    let v = vld1_u8(p);
    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(v))))
}

/// Four i8 values at `p` as i32 lanes.
#[inline(always)]
pub(crate) unsafe fn i8x4(p: *const u8) -> int32x4_t {
    let v = vld1_s8(p as *const i8);
    vmovl_s16(vget_low_s16(vmovl_s8(v)))
}

/// The end of one K-quant super-block for row `r`: `y += isum * (D * xd)`
/// and, for Q4_K, `y += msum * -(M * xd)`, as `kquant::tile_q4k_rows`.
#[inline(always)]
pub(crate) unsafe fn qk_finish(blk: *const u8, xd: f32, isum: &[int32x4_t; 4], msum: Option<&[int32x4_t; 4]>, y: *mut f32) {
    for q in 0..4 {
        let yp = y.add(4 * q);
        let dl = vmulq_n_f32(vld1q_f32((blk as *const f32).add(4 * q)), xd);
        let mut acc = vfmaq_f32(vld1q_f32(yp), vcvtq_f32_s32(isum[q]), dl);
        if let Some(m) = msum {
            let ml = vnegq_f32(vmulq_n_f32(vld1q_f32((blk.add(64) as *const f32).add(4 * q)), xd));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(m[q]), ml);
        }
        vst1q_f32(yp, acc);
    }
}

/// `msum` of one Q4_K super-block for one row: per column
/// `sum_j min[j] * (s[2j] + s[2j + 1])`.
#[inline(always)]
pub(crate) unsafe fn q4k_msum(blk: *const u8, s: *const i32) -> [int32x4_t; 4] {
    let mut m = [vdupq_n_s32(0); 4];
    for j in 0..8 {
        let sj = vdupq_n_s32(*s.add(2 * j) + *s.add(2 * j + 1));
        for q in 0..4 {
            m[q] = vmlaq_s32(m[q], u8x4(blk.add(256 + j * 16 + 4 * q)), sj);
        }
    }
    m
}

fn tile_q4k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q4K_PANEL_BYTES, 2);
    unsafe { tile_q4k_k(xq.as_ptr() as *const i8, xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// `smlal` into 16 bits, then one widening fold per sub-block: a nibble
/// times an activation is at most 15 * 128, and a 16-bit lane takes eight
/// of them (four vectors, low and high nibbles) with room to spare.
unsafe fn tile_q4k_k(xq: *const i8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    const R: usize = 2;
    let m4 = vdupq_n_u8(0x0f);
    for b in 0..nb {
        let blk = w.add(b * Q4K_PANEL_BYTES);
        let mut isum = [[vdupq_n_s32(0); 4]; R];
        for j in 0..8 {
            let mut xr = [[vdupq_n_s8(0); 2]; R];
            for r in 0..R {
                let p = xq.add((b * R + r) * QK_K + 32 * j);
                xr[r] = [vld1q_s8(p), vld1q_s8(p.add(16))];
            }
            let mut acc = [[vdupq_n_s16(0); 8]; R];
            macro_rules! vec {
                ($v:literal) => {
                    for q in 0..4 {
                        let wv = vld1q_u8(blk.add(384 + (j * 4 + $v) * 64 + 16 * q));
                        let lo = vreinterpretq_s8_u8(vandq_u8(wv, m4));
                        let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(wv));
                        for r in 0..R {
                            let xl = dup4!(xr[r][0], $v);
                            let xh = dup4!(xr[r][1], $v);
                            acc[r][2 * q] = vmlal_s8(acc[r][2 * q], vget_low_s8(lo), vget_low_s8(xl));
                            acc[r][2 * q + 1] = vmlal_high_s8(acc[r][2 * q + 1], lo, xl);
                            acc[r][2 * q] = vmlal_s8(acc[r][2 * q], vget_low_s8(hi), vget_low_s8(xh));
                            acc[r][2 * q + 1] = vmlal_high_s8(acc[r][2 * q + 1], hi, xh);
                        }
                    }
                };
            }
            vec!(0);
            vec!(1);
            vec!(2);
            vec!(3);
            for q in 0..4 {
                let sc = u8x4(blk.add(128 + j * 16 + 4 * q));
                for r in 0..R {
                    let dot = vpaddq_s32(vpaddlq_s16(acc[r][2 * q]), vpaddlq_s16(acc[r][2 * q + 1]));
                    isum[r][q] = vmlaq_s32(isum[r][q], dot, sc);
                }
            }
        }
        for r in 0..R {
            let m = q4k_msum(blk, xs.add((b * R + r) * 16));
            qk_finish(blk, *xd.add(b * R + r), &isum[r], Some(&m), y.add(16 * r));
        }
    }
}

fn tile_q5k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q5K_PANEL_BYTES, 2);
    unsafe { tile_q5k_k(xq.as_ptr() as *const i8, xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// As `tile_q4k_k` for Q5_K: a 5-bit value (0..31) times an activation
/// (-128..127) is at most 31 * 128 = 3968 in magnitude, and a 16-bit lane
/// takes all eight vectors of a sub-block (31744 < 32768) without overflow.
unsafe fn tile_q5k_k(xq: *const i8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    const R: usize = 2;
    for b in 0..nb {
        let blk = w.add(b * Q5K_PANEL_BYTES);
        let mut isum = [[vdupq_n_s32(0); 4]; R];
        for j in 0..8 {
            let mut xr = [[vdupq_n_s8(0); 2]; R];
            for r in 0..R {
                let p = xq.add((b * R + r) * QK_K + 32 * j);
                xr[r] = [vld1q_s8(p), vld1q_s8(p.add(16))];
            }
            let mut acc = [[vdupq_n_s16(0); 8]; R];
            macro_rules! vec {
                ($v:literal, $h:literal, $l:literal) => {
                    for q in 0..4 {
                        let wv = vld1q_s8(blk.add(384 + (j * 8 + $v) * 64 + 16 * q) as *const i8);
                        for r in 0..R {
                            let xv = dup4!(xr[r][$h], $l);
                            acc[r][2 * q] = vmlal_s8(acc[r][2 * q], vget_low_s8(wv), vget_low_s8(xv));
                            acc[r][2 * q + 1] = vmlal_high_s8(acc[r][2 * q + 1], wv, xv);
                        }
                    }
                };
            }
            vec!(0, 0, 0);
            vec!(1, 0, 1);
            vec!(2, 0, 2);
            vec!(3, 0, 3);
            vec!(4, 1, 0);
            vec!(5, 1, 1);
            vec!(6, 1, 2);
            vec!(7, 1, 3);
            for q in 0..4 {
                let sc = u8x4(blk.add(128 + j * 16 + 4 * q));
                for r in 0..R {
                    let dot = vpaddq_s32(vpaddlq_s16(acc[r][2 * q]), vpaddlq_s16(acc[r][2 * q + 1]));
                    isum[r][q] = vmlaq_s32(isum[r][q], dot, sc);
                }
            }
        }
        for r in 0..R {
            let m = q4k_msum(blk, xs.add((b * R + r) * 16));
            qk_finish(blk, *xd.add(b * R + r), &isum[r], Some(&m), y.add(16 * r));
        }
    }
}

fn tile_q6k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q6K_PANEL_BYTES, 2);
    unsafe { tile_q6k_k(xq.as_ptr() as *const i8, xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// As `tile_q4k_k` for Q6_K: a 6-bit value times a Q8_K activation is at
/// most 63 * 127 in magnitude, and a 16-bit lane takes the four of a
/// sub-block (32004 < 32767).
unsafe fn tile_q6k_k(xq: *const i8, xd: *const f32, xs: *const i32, w: *const u8, nb: usize, y: *mut f32) {
    const R: usize = 2;
    for b in 0..nb {
        let blk = w.add(b * Q6K_PANEL_BYTES);
        let mut isum = [[vdupq_n_s32(0); 4]; R];
        for j in 0..16 {
            let mut xr = [vdupq_n_s8(0); R];
            for r in 0..R {
                xr[r] = vld1q_s8(xq.add((b * R + r) * QK_K + 16 * j));
            }
            let mut acc = [[vdupq_n_s16(0); 8]; R];
            macro_rules! vec {
                ($v:literal) => {
                    for q in 0..4 {
                        let wv = vld1q_s8(blk.add(320 + (j * 4 + $v) * 64 + 16 * q) as *const i8);
                        for r in 0..R {
                            let xv = dup4!(xr[r], $v);
                            acc[r][2 * q] = vmlal_s8(acc[r][2 * q], vget_low_s8(wv), vget_low_s8(xv));
                            acc[r][2 * q + 1] = vmlal_high_s8(acc[r][2 * q + 1], wv, xv);
                        }
                    }
                };
            }
            vec!(0);
            vec!(1);
            vec!(2);
            vec!(3);
            for q in 0..4 {
                let sc = i8x4(blk.add(64 + j * 16 + 4 * q));
                for r in 0..R {
                    let dot = vpaddq_s32(vpaddlq_s16(acc[r][2 * q]), vpaddlq_s16(acc[r][2 * q + 1]));
                    let off = vdupq_n_s32(32 * *xs.add((b * R + r) * 16 + j));
                    isum[r][q] = vmlaq_s32(isum[r][q], vsubq_s32(dot, off), sc);
                }
            }
        }
        for r in 0..R {
            qk_finish(blk, *xd.add(b * R + r), &isum[r], None, y.add(16 * r));
        }
    }
}

// ---------------------------------------------------------- vector helpers

/// The AVX2 set's horizontal sum of eight lanes held as `lo` (0..4) and
/// `hi` (4..8): `h = lo + hi`, then `(h0 + h2) + (h1 + h3)`.
#[inline(always)]
unsafe fn hsum8(lo: float32x4_t, hi: float32x4_t) -> f32 {
    let h = vaddq_f32(lo, hi);
    let a = vgetq_lane_f32::<0>(h) + vgetq_lane_f32::<2>(h);
    let b = vgetq_lane_f32::<1>(h) + vgetq_lane_f32::<3>(h);
    a + b
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    unsafe { dot_k(a.as_ptr(), b.as_ptr(), n) }
}

/// Two eight-lane accumulators over steps of 16, as the AVX2 set's `dot`.
unsafe fn dot_k(a: *const f32, b: *const f32, n: usize) -> f32 {
    let z = vdupq_n_f32(0.0);
    let (mut s0l, mut s0h, mut s1l, mut s1h) = (z, z, z, z);
    let mut i = 0;
    while i + 16 <= n {
        s0l = vfmaq_f32(s0l, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        s0h = vfmaq_f32(s0h, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
        s1l = vfmaq_f32(s1l, vld1q_f32(a.add(i + 8)), vld1q_f32(b.add(i + 8)));
        s1h = vfmaq_f32(s1h, vld1q_f32(a.add(i + 12)), vld1q_f32(b.add(i + 12)));
        i += 16;
    }
    if i + 8 <= n {
        s0l = vfmaq_f32(s0l, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        s0h = vfmaq_f32(s0h, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
        i += 8;
    }
    let mut s = hsum8(vaddq_f32(s0l, s1l), vaddq_f32(s0h, s1h));
    while i < n {
        s += *a.add(i) * *b.add(i);
        i += 1;
    }
    s
}

fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    let n4 = n / 4 * 4;
    unsafe {
        let (xp, yp) = (x.as_ptr(), y.as_mut_ptr());
        let mut i = 0;
        while i < n4 {
            vst1q_f32(yp.add(i), vfmaq_n_f32(vld1q_f32(yp.add(i)), vld1q_f32(xp.add(i)), a));
            i += 4;
        }
    }
    for i in n4..n {
        y[i] = a.mul_add(x[i], y[i]);
    }
}

fn mul_acc(a: &[f32], b: &[f32], y: &mut [f32]) {
    let n = y.len().min(a.len()).min(b.len());
    let n4 = n / 4 * 4;
    unsafe {
        let (ap, bp, yp) = (a.as_ptr(), b.as_ptr(), y.as_mut_ptr());
        let mut i = 0;
        while i < n4 {
            vst1q_f32(yp.add(i), vfmaq_f32(vld1q_f32(yp.add(i)), vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))));
            i += 4;
        }
    }
    for i in n4..n {
        y[i] = a[i].mul_add(b[i], y[i]);
    }
}

// ------------------------------------------------------- element-wise, exact

/// The scalar `kernels::exp`, lane by lane, with the same operations in the
/// same order (no fusing), so it agrees with it to the bit. `fmin`/`fmax`
/// pass a NaN through, as the scalar clamps do.
#[inline(always)]
pub(crate) unsafe fn exp4(x: float32x4_t) -> float32x4_t {
    let c = |v: f32| vdupq_n_f32(v);
    let x = vmaxq_f32(c(-87.0), vminq_f32(c(88.0), x));
    let t = vaddq_f32(vmulq_f32(x, c(1.442_695)), c(12_582_912.0));
    let n = vsubq_f32(t, c(12_582_912.0));
    let r = vsubq_f32(vsubq_f32(x, vmulq_f32(n, c(0.693_145_75))), vmulq_f32(n, c(1.428_606_8e-6)));
    let mut p = vaddq_f32(c(0.008_333_334), vmulq_f32(r, c(0.001_388_888_9)));
    p = vaddq_f32(c(0.041_666_668), vmulq_f32(r, p));
    p = vaddq_f32(c(0.166_666_67), vmulq_f32(r, p));
    p = vaddq_f32(c(0.5), vmulq_f32(r, p));
    p = vaddq_f32(c(1.0), vmulq_f32(r, p));
    p = vaddq_f32(c(1.0), vmulq_f32(r, p));
    let bits = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)));
    vmulq_f32(p, vreinterpretq_f32_s32(bits))
}

#[inline(always)]
unsafe fn silu4(x: float32x4_t) -> float32x4_t {
    vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0), exp4(vnegq_f32(x))))
}

#[inline(always)]
unsafe fn sigmoid4(x: float32x4_t) -> float32x4_t {
    vdivq_f32(vdupq_n_f32(1.0), vaddq_f32(vdupq_n_f32(1.0), exp4(vnegq_f32(x))))
}

/// The scalar `kernels::gelu` lane by lane: the same operations in the
/// same order, none fused.
#[inline(always)]
unsafe fn gelu4(x: float32x4_t) -> float32x4_t {
    use voxasr_core::kernels::{GELU_A, GELU_C2};
    let c = |v: f32| vdupq_n_f32(v);
    let t = vmulq_f32(vmulq_f32(vaddq_f32(vmulq_f32(vmulq_f32(x, x), c(GELU_A)), c(1.0)), x), c(GELU_C2));
    vdivq_f32(x, vaddq_f32(c(1.0), exp4(vsubq_f32(c(0.0), t))))
}

/// `v > 0 ? v : 0`, as the scalar reference (a NaN gives 0, -0 gives +0).
#[inline(always)]
unsafe fn relu4(v: float32x4_t) -> float32x4_t {
    let z = vdupq_n_f32(0.0);
    vbslq_f32(vcgtq_f32(v, z), v, z)
}

fn epilogue(src: &[f32], bias: Option<&[f32]>, act: Act, accumulate: f32, dst: &mut [f32]) {
    let n = dst.len();
    assert!(src.len() >= n && bias.map(|b| b.len() >= n).unwrap_or(true), "epilogue: shapes");
    let n4 = n / 4 * 4;
    unsafe {
        let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
        let bp = bias.map(|b| b.as_ptr());
        let acc = vdupq_n_f32(accumulate);
        let mut i = 0;
        while i < n4 {
            let mut v = vld1q_f32(sp.add(i));
            if let Some(bp) = bp {
                v = vaddq_f32(v, vld1q_f32(bp.add(i)));
            }
            v = match act {
                Act::None => v,
                Act::Relu => relu4(v),
                Act::Silu => silu4(v),
                Act::Sigmoid => sigmoid4(v),
                Act::Gelu => gelu4(v),
            };
            if accumulate != 0.0 {
                v = vaddq_f32(vld1q_f32(dp.add(i)), vmulq_f32(acc, v));
            }
            vst1q_f32(dp.add(i), v);
            i += 4;
        }
    }
    for i in n4..n {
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

fn glu(a: &[f32], g: &[f32], out: &mut [f32]) {
    let n = out.len();
    assert!(a.len() >= n && g.len() >= n, "glu: shapes");
    let n4 = n / 4 * 4;
    unsafe {
        let (ap, gp, op) = (a.as_ptr(), g.as_ptr(), out.as_mut_ptr());
        let mut i = 0;
        while i < n4 {
            vst1q_f32(op.add(i), vmulq_f32(vld1q_f32(ap.add(i)), sigmoid4(vld1q_f32(gp.add(i)))));
            i += 4;
        }
    }
    for i in n4..n {
        out[i] = a[i] * voxasr_core::kernels::sigmoid(g[i]);
    }
}

fn bn_silu(y: &mut [f32], scale: &[f32], shift: &[f32]) {
    let n = y.len();
    assert!(scale.len() >= n && shift.len() >= n, "bn_silu: shapes");
    let n4 = n / 4 * 4;
    unsafe {
        let (yp, sp, hp) = (y.as_mut_ptr(), scale.as_ptr(), shift.as_ptr());
        let mut i = 0;
        while i < n4 {
            let v = vaddq_f32(vmulq_f32(vld1q_f32(yp.add(i)), vld1q_f32(sp.add(i))), vld1q_f32(hp.add(i)));
            vst1q_f32(yp.add(i), silu4(v));
            i += 4;
        }
    }
    for i in n4..n {
        y[i] = voxasr_core::kernels::silu(y[i] * scale[i] + shift[i]);
    }
}

/// `x = exp(x - m)` and the sum: eight lanes summed as the AVX2 set does,
/// then the tail in order.
fn exp_sum(x: &mut [f32], m: f32) -> f32 {
    let n = x.len();
    let n8 = n / 8 * 8;
    let mut s = unsafe {
        let xp = x.as_mut_ptr();
        let mv = vdupq_n_f32(m);
        let (mut sl, mut sh) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0;
        while i < n8 {
            let el = exp4(vsubq_f32(vld1q_f32(xp.add(i)), mv));
            let eh = exp4(vsubq_f32(vld1q_f32(xp.add(i + 4)), mv));
            vst1q_f32(xp.add(i), el);
            vst1q_f32(xp.add(i + 4), eh);
            sl = vaddq_f32(sl, el);
            sh = vaddq_f32(sh, eh);
            i += 8;
        }
        hsum8(sl, sh)
    };
    for v in x[n8..].iter_mut() {
        let e = voxasr_core::kernels::exp(*v - m);
        *v = e;
        s += e;
    }
    s
}

/// As the AVX2 set: eight-lane sums for the mean and the variance (rows
/// that are not a multiple of eight go to the portable kernel).
fn layer_norm(x: &[f32], gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    let n = out.len();
    assert!(x.len() >= n && gamma.len() >= n && beta.len() >= n, "layer_norm: shapes");
    if n % 8 != 0 {
        return (voxasr_core::kernels::PORTABLE.layer_norm)(x, gamma, beta, eps, out);
    }
    unsafe {
        let (xp, gp, bp, op) = (x.as_ptr(), gamma.as_ptr(), beta.as_ptr(), out.as_mut_ptr());
        let z = vdupq_n_f32(0.0);
        let (mut sl, mut sh) = (z, z);
        let mut i = 0;
        while i < n {
            sl = vaddq_f32(sl, vld1q_f32(xp.add(i)));
            sh = vaddq_f32(sh, vld1q_f32(xp.add(i + 4)));
            i += 8;
        }
        let mean = hsum8(sl, sh) / n as f32;
        let mv = vdupq_n_f32(mean);
        let (mut vl, mut vh) = (z, z);
        i = 0;
        while i < n {
            let dl = vsubq_f32(vld1q_f32(xp.add(i)), mv);
            let dh = vsubq_f32(vld1q_f32(xp.add(i + 4)), mv);
            vl = vaddq_f32(vl, vmulq_f32(dl, dl));
            vh = vaddq_f32(vh, vmulq_f32(dh, dh));
            i += 8;
        }
        let var = hsum8(vl, vh) / n as f32;
        let inv = vdupq_n_f32(1.0 / (var + eps).sqrt());
        i = 0;
        while i < n {
            let d = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i)), mv), inv);
            vst1q_f32(op.add(i), vaddq_f32(vmulq_f32(d, vld1q_f32(gp.add(i))), vld1q_f32(bp.add(i))));
            i += 4;
        }
    }
}
