//! The Q8_0 tile on `smmla` (FEAT_I8MM, ARMv8.6 on). The rest of the set is
//! the dotprod set.
//!
//! `smmla` adds a 2x8 by 8x2 int8 product into a 2x2 block of 32-bit sums:
//! two rows of activations times two columns of weights over eight `k`, 32
//! multiply-adds per instruction against `sdot`'s 16. The Q8 block holds a
//! column's `k` in fours (`[group][16 columns][4]`), so two groups' vectors
//! are interleaved by 32-bit lanes (`zip1`/`zip2`) into the column pairs
//! `smmla` reads, and the 2x2 results are untangled by 64-bit lanes into
//! rows at the end of each block. Integer sums are exact and the f32 steps
//! are the portable set's, so the tile agrees with it to the bit.
//!
//! Rust's i8mm intrinsics are unstable, so `smmla` is inline assembly.

use core::arch::aarch64::*;
use core::arch::asm;
use voxasr_core::kernels::{KernelSet, PANEL, Q8_BLOCK_BYTES};

pub(crate) static SET: KernelSet = KernelSet { name: "neon-i8mm", q8_rows: 4, tile_q8, ..crate::dot::SET };

fn tile_q8(xq: &[u8], xd: &[f32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % Q8_BLOCK_BYTES == 0, "tile_q8: shapes");
    let nb = w.len() / Q8_BLOCK_BYTES;
    assert!(xq.len() == nb * 4 * 32 && xd.len() == nb * 4 && y.len() == 4 * PANEL, "tile_q8: shapes");
    unsafe { tile_q8_k(xq.as_ptr() as *const i8, xd.as_ptr(), w.as_ptr(), nb, y.as_mut_ptr()) }
}

/// `acc += a (2x8, rows) * b (2x8, columns)^T`, lanes `[r0c0, r0c1, r1c0, r1c1]`.
macro_rules! smmla {
    ($acc:expr, $a:expr, $b:expr) => {
        asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) $acc,
            a = in(vreg) $a,
            b = in(vreg) $b,
            options(pure, nomem, nostack, preserves_flags)
        )
    };
}

/// Four rows as two row pairs; 16 accumulators: row pair `p`, column pair
/// `c` (columns `2c`, `2c + 1`).
#[target_feature(enable = "i8mm")]
unsafe fn tile_q8_k(xq: *const i8, xd: *const f32, w: *const u8, nb: usize, y: *mut f32) {
    const R: usize = 4;
    for b in 0..nb {
        let blk = w.add(b * Q8_BLOCK_BYTES);
        let rows = xq.add(b * R * 32);
        let mut acc = [[vdupq_n_s32(0); 8]; 2];
        for e in 0..4 {
            // k 8e..8e+8 of rows (0, 1) and (2, 3).
            let a = [
                vcombine_s8(vld1_s8(rows.add(8 * e)), vld1_s8(rows.add(32 + 8 * e))),
                vcombine_s8(vld1_s8(rows.add(64 + 8 * e)), vld1_s8(rows.add(96 + 8 * e))),
            ];
            let g0 = blk.add(128 + (2 * e) * 64) as *const i32;
            let g1 = blk.add(128 + (2 * e + 1) * 64) as *const i32;
            for q in 0..4 {
                // Columns 4q..4q+4 of groups 2e and 2e+1, four k each.
                let w0 = vld1q_s32(g0.add(4 * q));
                let w1 = vld1q_s32(g1.add(4 * q));
                let b01 = vreinterpretq_s8_s32(vzip1q_s32(w0, w1));
                let b23 = vreinterpretq_s8_s32(vzip2q_s32(w0, w1));
                for p in 0..2 {
                    smmla!(acc[p][2 * q], a[p], b01);
                    smmla!(acc[p][2 * q + 1], a[p], b23);
                }
            }
        }
        let sc = blk as *const f32;
        for p in 0..2 {
            for half in 0..2 {
                let r = 2 * p + half;
                let d = *xd.add(b * R + r);
                for q in 0..4 {
                    let (c01, c23) = (vreinterpretq_s64_s32(acc[p][2 * q]), vreinterpretq_s64_s32(acc[p][2 * q + 1]));
                    let row = vreinterpretq_s32_s64(if half == 0 { vzip1q_s64(c01, c23) } else { vzip2q_s64(c01, c23) });
                    let yp = y.add(16 * r + 4 * q);
                    vst1q_f32(yp, vfmaq_f32(vld1q_f32(yp), vcvtq_f32_s32(row), vmulq_n_f32(vld1q_f32(sc.add(4 * q)), d)));
                }
            }
        }
    }
}
