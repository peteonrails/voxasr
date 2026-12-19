//! x86-64 kernel sets for voxasr, chosen once at run time.
//!
//! The binary is compiled for the x86-64 baseline; each kernel is a
//! `#[target_feature]` function behind a safe, shape-checking wrapper, and a
//! set is handed out only after `is_x86_feature_detected!` (which also
//! checks that the OS saves the wide registers) confirms the processor runs
//! it. Release check: zmm instructions appear only in `avx512`.
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
// The kernels index fixed-size register arrays by row; the fast exp's
// constants are deliberate.
#![allow(clippy::needless_range_loop, clippy::approx_constant, clippy::manual_is_multiple_of)]

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;

use voxasr_core::kernels::KernelSet;

/// What the running processor supports, as far as voxasr's kernels care.
#[derive(Clone, Copy, Debug, Default)]
pub struct Features {
    pub avx2_fma_f16c: bool,
    pub avx512: bool,
    pub avx512_vnni: bool,
}

pub fn detect() -> Features {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
        let avx512 = avx2 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl");
        Features { avx2_fma_f16c: avx2, avx512, avx512_vnni: avx512 && is_x86_feature_detected!("avx512vnni") }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Features::default()
    }
}

/// The kernel sets this processor can run, best first (the portable set,
/// in `voxasr_core::kernels::PORTABLE`, is not listed).
pub fn kernel_sets() -> Vec<&'static KernelSet> {
    let mut v: Vec<&'static KernelSet> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        let f = detect();
        if f.avx512 {
            v.push(if f.avx512_vnni { &avx512::SET } else { &avx512::SET_NO_VNNI });
        }
        if f.avx2_fma_f16c {
            v.push(&avx2::SET);
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use voxasr_core::kernels::{f16_to_f32, f32_to_f16, KernelSet, PANEL, PORTABLE};

    fn sets() -> Vec<&'static KernelSet> {
        let mut v = super::kernel_sets();
        v.push(&PORTABLE);
        v
    }

    /// Weights as binary16 bits and widened, x, for four panels over k.
    fn data(k: usize, seed: u32) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
        let mut s = seed;
        let mut next = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let bits: Vec<u16> = (0..4 * k * PANEL).map(|_| f32_to_f16(next() * 0.3)).collect();
        let wide: Vec<f32> = bits.iter().map(|&b| f16_to_f32(b)).collect();
        let x: Vec<f32> = (0..k).map(|_| next()).collect();
        (bits, wide, x)
    }

    /// The binary16 decoder paths compute the f32 paths' chains bit for bit:
    /// `matvec4_f16` equals `matvec4_f32` on the widened weights, and each
    /// row of `tile_f16` from zero (the joint's window) equals `matvec4`.
    #[test]
    fn f16_decoder_kernels_match_f32_bitwise() {
        for ks in sets() {
            for &k in &[1usize, 7, 640, 1280] {
                let (bits, wide, x) = data(k, k as u32 * 31 + 7);
                let mut a = vec![0.0f32; 4 * PANEL];
                let mut b = vec![0.0f32; 4 * PANEL];
                (ks.matvec4_f32)(&x, &wide, &mut a);
                (ks.matvec4_f16)(&x, &bits, &mut b);
                assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "{} k={}: matvec4_f16", ks.name, k);
                // Row j of the window holds x; the others hold other values.
                let r = ks.tile_rows;
                for p in 0..4 {
                    let panel = &bits[p * k * PANEL..(p + 1) * k * PANEL];
                    let mut xw = vec![0.0f32; k * r];
                    for c in 0..k {
                        for j in 0..r {
                            xw[c * r + j] = if j == r / 2 { x[c] } else { x[(c + j) % k] * 0.5 };
                        }
                    }
                    let mut y = vec![0.0f32; r * PANEL];
                    (ks.tile_f16)(&xw, panel, &mut y);
                    let row = &y[(r / 2) * PANEL..(r / 2 + 1) * PANEL];
                    let want = &a[p * PANEL..(p + 1) * PANEL];
                    assert!(row.iter().zip(want).all(|(p, q)| p.to_bits() == q.to_bits()), "{} k={}: tile_f16 row", ks.name, k);
                }
            }
        }
    }
}
