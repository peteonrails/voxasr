//! Int8 tiles on `sdot` (FEAT_DotProd, ARMv8.2 on; Oryon, Cortex-A76 and
//! Neoverse N1 have it). The rest of the set is the baseline NEON set.
//!
//! The panel layouts were made for 4-byte dot products: in a Q8 block, a
//! Q4_K or a Q6_K vector, each 32-bit lane of a 16-byte load is one column's
//! four consecutive `k`, so `sdot` by element (the row's four activations as
//! one lane of a register) adds a column's four products straight into its
//! 32-bit sum. Nibbles and 6-bit values are non-negative and fit `sdot`'s
//! signed bytes. Every integer sum is exact, then the f32 steps are the
//! portable set's, so these tiles agree with it to the bit.

use crate::neon::{i8x4, q4k_msum, qk_finish, qk_shapes, u8x4};
use core::arch::aarch64::*;
use voxasr_core::kernels::{KernelSet, PANEL, Q8_BLOCK_BYTES};
use voxasr_core::kquant::{Q4K_PANEL_BYTES, Q5K_PANEL_BYTES, Q6K_PANEL_BYTES, QK_K};

pub(crate) static SET: KernelSet = KernelSet { name: "neon-dotprod", q8_rows: 4, tile_q8, qk_rows: 2, tile_q4k, tile_q5k, tile_q6k, ..crate::neon::SET };

fn tile_q8(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % Q8_BLOCK_BYTES == 0, "tile_q8: shapes");
    let nb = w.len() / Q8_BLOCK_BYTES;
    assert!(xq.len() == nb * 4 * 32 && xd.len() == nb * 4 && y.len() == 4 * PANEL, "tile_q8: shapes");
    unsafe { tile_q8_k(xq.as_ptr() as *const i8, xd.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// Four rows: 16 integer accumulators (four per row), the four weight
/// vectors of a group, and each row's 16 activation bytes for four groups.
#[target_feature(enable = "dotprod")]
unsafe fn tile_q8_k(xq: *const i8, xd: *const f32, w: *const u8, nb: usize, y: *mut f32) {
    const R: usize = 4;
    for b in 0..nb {
        let blk = w.add(b * Q8_BLOCK_BYTES);
        let mut acc = [[vdupq_n_s32(0); 4]; R];
        for h in 0..2 {
            let mut xr = [vdupq_n_s8(0); R];
            for r in 0..R {
                xr[r] = vld1q_s8(xq.add((b * R + r) * 32 + 16 * h));
            }
            macro_rules! group {
                ($l:literal) => {
                    let wg = blk.add(128 + (4 * h + $l) * 64) as *const i8;
                    let wv = [vld1q_s8(wg), vld1q_s8(wg.add(16)), vld1q_s8(wg.add(32)), vld1q_s8(wg.add(48))];
                    for r in 0..R {
                        for q in 0..4 {
                            acc[r][q] = vdotq_laneq_s32::<$l>(acc[r][q], wv[q], xr[r]);
                        }
                    }
                };
            }
            group!(0);
            group!(1);
            group!(2);
            group!(3);
        }
        let sc = blk as *const f32;
        for r in 0..R {
            let d = *xd.add(b * R + r);
            for q in 0..4 {
                let yp = y.add(16 * r + 4 * q);
                vst1q_f32(yp, vfmaq_f32(vld1q_f32(yp), vcvtq_f32_s32(acc[r][q]), vmulq_n_f32(vld1q_f32(sc.add(4 * q)), d)));
            }
        }
    }
}

fn tile_q4k(xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    let nb = qk_shapes(xq, xd, xs, w, y, Q4K_PANEL_BYTES, 2);
    unsafe { tile_q4k_k(xq.as_ptr() as *const i8, xd.as_ptr(), xs.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

#[target_feature(enable = "dotprod")]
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
            let mut dot = [[vdupq_n_s32(0); 4]; R];
            macro_rules! vec {
                ($v:literal) => {
                    for q in 0..4 {
                        let wv = vld1q_u8(blk.add(384 + (j * 4 + $v) * 64 + 16 * q));
                        let lo = vreinterpretq_s8_u8(vandq_u8(wv, m4));
                        let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(wv));
                        for r in 0..R {
                            dot[r][q] = vdotq_laneq_s32::<$v>(dot[r][q], lo, xr[r][0]);
                            dot[r][q] = vdotq_laneq_s32::<$v>(dot[r][q], hi, xr[r][1]);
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
                    isum[r][q] = vmlaq_s32(isum[r][q], dot[r][q], sc);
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

#[target_feature(enable = "dotprod")]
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
            let mut dot = [[vdupq_n_s32(0); 4]; R];
            macro_rules! vec {
                ($v:literal, $h:literal, $l:literal) => {
                    for q in 0..4 {
                        let wv = vld1q_s8(blk.add(384 + (j * 8 + $v) * 64 + 16 * q) as *const i8);
                        for r in 0..R {
                            dot[r][q] = vdotq_laneq_s32::<$l>(dot[r][q], wv, xr[r][$h]);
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
                    isum[r][q] = vmlaq_s32(isum[r][q], dot[r][q], sc);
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

#[target_feature(enable = "dotprod")]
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
            let mut dot = [[vdupq_n_s32(0); 4]; R];
            macro_rules! vec {
                ($v:literal) => {
                    for q in 0..4 {
                        let wv = vld1q_s8(blk.add(320 + (j * 4 + $v) * 64 + 16 * q) as *const i8);
                        for r in 0..R {
                            dot[r][q] = vdotq_laneq_s32::<$v>(dot[r][q], wv, xr[r]);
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
                    let off = vdupq_n_s32(32 * *xs.add((b * R + r) * 16 + j));
                    isum[r][q] = vmlaq_s32(isum[r][q], vsubq_s32(dot[r][q], off), sc);
                }
            }
        }
        for r in 0..R {
            qk_finish(blk, *xd.add(b * R + r), &isum[r], None, y.add(16 * r));
        }
    }
}
