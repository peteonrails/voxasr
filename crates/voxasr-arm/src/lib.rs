//! AArch64 kernel sets for voxasr, chosen once at run time.
//!
//! Three tiers, best first:
//! - `neon-i8mm`: the Q8_0 tile on `smmla` (FEAT_I8MM), K-quants on `sdot`.
//! - `neon-dotprod`: the int8 tiles (Q8_0, Q4_K, Q6_K) on `sdot`.
//! - `neon`: Advanced SIMD as every ARMv8-A core has it.
//!
//! All three share the f32 and binary16 kernels (binary16 weights stay
//! resident and are widened in the kernel) and differ only in the int8
//! tiles. No SVE: Qualcomm's Oryon has none, and 128-bit NEON is what every
//! target here runs. A set is handed out only after
//! `is_aarch64_feature_detected!` (the kernel's HWCAPs) says the processor
//! runs it; a binary built for a newer baseline (`-C target-cpu=...`) still
//! gets the set its baseline implies.
//!
//! Every kernel is a safe, shape-checking wrapper around an `unsafe` body.
//! Products and element-wise kernels agree with the portable set to the bit
//! (both fuse every multiply-add on AArch64); `dot`, `exp_sum` and
//! `layer_norm` sum in eight lanes as the AVX2 set does.
#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
// The kernels index fixed-size register arrays by row; the fast exp's
// constants are deliberate.
#![allow(clippy::needless_range_loop, clippy::approx_constant, clippy::manual_is_multiple_of, clippy::missing_safety_doc)]

#[cfg(target_arch = "aarch64")]
mod dot;
#[cfg(target_arch = "aarch64")]
mod i8mm;
#[cfg(target_arch = "aarch64")]
mod neon;

use voxasr_core::kernels::KernelSet;

/// What the running processor supports, as far as voxasr cares (the int8
/// tiers, and the half-precision and SVE bits for the record).
#[derive(Clone, Copy, Debug, Default)]
pub struct Features {
    pub neon: bool,
    /// FEAT_FP16: half-precision arithmetic (not used by the kernels:
    /// binary16 weights are widened, which base ARMv8 does exactly).
    pub fp16: bool,
    /// FEAT_FHM: `fmlal` (half to single multiply-add), not used.
    pub fhm: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub bf16: bool,
    pub sve: bool,
}

pub fn detect() -> Features {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::is_aarch64_feature_detected as has;
        Features {
            neon: has!("neon"),
            fp16: has!("fp16"),
            fhm: has!("fhm"),
            dotprod: has!("dotprod"),
            i8mm: has!("i8mm"),
            bf16: has!("bf16"),
            sve: has!("sve"),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        Features::default()
    }
}

/// The kernel sets this processor can run, best first (the portable set,
/// in `voxasr_core::kernels::PORTABLE`, is not listed).
pub fn kernel_sets() -> Vec<&'static KernelSet> {
    #[allow(unused_mut)]
    let mut v: Vec<&'static KernelSet> = Vec::new();
    #[cfg(target_arch = "aarch64")]
    {
        let f = detect();
        if f.neon {
            if f.dotprod && f.i8mm {
                v.push(&i8mm::SET);
            }
            if f.dotprod {
                v.push(&dot::SET);
            }
            v.push(&neon::SET);
        }
    }
    v
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use voxasr_core::kernels::{f16_to_f32, f32_to_f16, pack_panel_q8, quantize_rows_q8, KernelSet, PANEL, PORTABLE, Q8_BLOCK_BYTES};
    use voxasr_core::kquant::{pack_panel_q4k, pack_panel_q5k, pack_panel_q6k, quantize_rows_q8k, Q4K_BLOCK, Q4K_PANEL_BYTES, Q5K_BLOCK, Q5K_PANEL_BYTES, Q6K_BLOCK, Q6K_PANEL_BYTES, QK_K};
    use voxasr_core::ops::Act;

    fn sets() -> Vec<&'static KernelSet> {
        super::kernel_sets()
    }

    fn rng(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 8
        }
    }

    fn vals(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut next = rng(seed);
        (0..n).map(|_| ((next() as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * scale).collect()
    }

    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()))
    }

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        let m = b.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
        a.len() == b.len() && a.iter().zip(b).all(|(p, q)| (p - q).abs() <= tol * m)
    }

    #[test]
    fn this_processor_has_the_sets_it_claims() {
        let f = super::detect();
        assert!(f.neon, "AArch64 Linux always has Advanced SIMD");
        let names: Vec<&str> = sets().iter().map(|s| s.name).collect();
        eprintln!("features {:?}, sets {:?}", f, names);
        assert_eq!(names.last(), Some(&"neon"));
    }

    /// The f32 and binary16 products are the portable set's FMA chains:
    /// bit for bit, at every `k` (odd ones included) and from a nonzero `y`.
    #[test]
    fn products_match_portable_bitwise() {
        for ks in sets() {
            for &k in &[1usize, 3, 7, 16, 33, 640, 1031] {
                let w = vals(4 * k * PANEL, k as u32 + 1, 0.3);
                // Binary16 with zeros and subnormals mixed in.
                let mut bits: Vec<u16> = w.iter().map(|&v| f32_to_f16(v)).collect();
                for i in (0..bits.len()).step_by(37) {
                    bits[i] = (i % 1023 + 1) as u16 | if i % 2 == 0 { 0 } else { 0x8000 };
                }
                for i in (5..bits.len()).step_by(53) {
                    bits[i] = 0;
                }
                let x = vals(k, k as u32 + 7, 1.0);
                // matvec4, f32 and binary16.
                let (mut a, mut b) = (vec![0.0f32; 4 * PANEL], vec![0.0f32; 4 * PANEL]);
                (PORTABLE.matvec4_f32)(&x, &w, &mut a);
                (ks.matvec4_f32)(&x, &w, &mut b);
                assert!(same(&a, &b), "{} k={}: matvec4_f32", ks.name, k);
                (PORTABLE.matvec4_f16)(&x, &bits, &mut a);
                (ks.matvec4_f16)(&x, &bits, &mut b);
                assert!(same(&a, &b), "{} k={}: matvec4_f16", ks.name, k);
                // The tiles, one panel, rows by the set's own tile shape;
                // the reference runs its own row count over the same rows.
                for (rows, name) in [(ks.tile_rows, "tile_f16"), (ks.block_rows, "block_f32")] {
                    let xt = vals(k * rows, k as u32 + 11, 1.0);
                    let y0 = vals(rows * PANEL * ks.block_panels.max(1), 99, 0.5);
                    let panels = if name == "block_f32" { ks.block_panels } else { 1 };
                    let mut got = y0[..rows * PANEL * panels].to_vec();
                    if name == "tile_f16" {
                        (ks.tile_f16)(&xt, &bits[..k * PANEL], &mut got);
                    } else {
                        (ks.block_f32)(&xt, &w[..panels * k * PANEL], &mut got);
                    }
                    // Reference: each row alone through a 4-row portable tile.
                    for j in 0..rows {
                        for p in 0..panels {
                            let mut xr = vec![0.0f32; k * 4];
                            for c in 0..k {
                                xr[c * 4] = xt[c * rows + j];
                            }
                            let mut yr = vec![0.0f32; 4 * PANEL];
                            yr[..PANEL].copy_from_slice(&y0[j * PANEL * panels + p * PANEL..j * PANEL * panels + (p + 1) * PANEL]);
                            if name == "tile_f16" {
                                (PORTABLE.tile_f16)(&xr, &bits[..k * PANEL], &mut yr);
                            } else {
                                (PORTABLE.block_f32)(&xr, &w[p * k * PANEL..(p + 1) * k * PANEL], &mut yr);
                            }
                            let g = &got[j * PANEL * panels + p * PANEL..j * PANEL * panels + (p + 1) * PANEL];
                            assert!(same(g, &yr[..PANEL]), "{} k={}: {} row {}", ks.name, k, name, j);
                        }
                    }
                }
            }
        }
    }

    /// The Q8_0 decoder paths: `matvec4_q8w` equals the portable set's, and
    /// each row of `tile_q8w` equals the one-row result.
    #[test]
    fn q8w_kernels_match_portable_bitwise() {
        for ks in sets() {
            for &k in &[32usize, 640, 1280] {
                let mut next = rng(k as u32 * 17 + 3);
                let q: Vec<i8> = (0..4 * k * PANEL).map(|_| (next() & 0xff) as u8 as i8).collect();
                let d: Vec<f32> = (0..4 * (k / 32) * PANEL).map(|_| f16_to_f32(f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-6))).collect();
                let x = vals(k, k as u32, 1.0);
                let (mut a, mut b) = (vec![0.0f32; 4 * PANEL], vec![0.0f32; 4 * PANEL]);
                (PORTABLE.matvec4_q8w)(&x, &q, &d, &mut a);
                (ks.matvec4_q8w)(&x, &q, &d, &mut b);
                assert!(same(&a, &b), "{} k={}: matvec4_q8w", ks.name, k);
                let r = ks.tile_rows;
                for p in 0..4 {
                    let (pq, pd) = (&q[p * k * PANEL..(p + 1) * k * PANEL], &d[p * (k / 32) * PANEL..(p + 1) * (k / 32) * PANEL]);
                    let mut xw = vec![0.0f32; k * r];
                    for c in 0..k {
                        for j in 0..r {
                            xw[c * r + j] = if j == r - 1 { x[c] } else { x[(c + j) % k] * 0.25 };
                        }
                    }
                    let mut y = vec![0.0f32; r * PANEL];
                    (ks.tile_q8w)(&xw, pq, pd, &mut y);
                    assert!(same(&y[(r - 1) * PANEL..], &a[p * PANEL..(p + 1) * PANEL]), "{} k={}: tile_q8w row", ks.name, k);
                }
            }
        }
    }

    #[test]
    fn widen_matches_portable() {
        let src: Vec<u16> = (0..=0xffffu32).map(|h| h as u16).filter(|&h| (h >> 10) & 0x1f != 0x1f).collect();
        for ks in sets() {
            for n in [0usize, 1, 7, 8, 9, 100, src.len()] {
                let mut a = vec![0.0f32; n];
                let mut b = vec![0.0f32; n];
                (PORTABLE.widen)(&src[..n], &mut a);
                (ks.widen)(&src[..n], &mut b);
                assert!(same(&a, &b), "{} n={}: widen", ks.name, n);
            }
        }
    }

    /// A random Q8 panel (`k` a multiple of 32) and `rows` rows of
    /// quantized activations, including the int8 extremes.
    fn q8_case(k: usize, rows: usize, seed: u32) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let mut next = rng(seed);
        let n = 13; // a partial panel: rows past 13 are zero
        let mut bytes = Vec::new();
        for _ in 0..n {
            for _ in 0..k / 32 {
                bytes.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-4 + 1e-5).to_le_bytes());
                for i in 0..32 {
                    let v = match next() % 17 {
                        0 => -128i32,
                        1 => 127,
                        _ => (next() % 255) as i32 - 127,
                    };
                    let _ = i;
                    bytes.push(v as i8 as u8);
                }
            }
        }
        let mut panel = vec![0u8; (k / 32) * Q8_BLOCK_BYTES];
        pack_panel_q8(&bytes, n, k, 0, &mut panel);
        let mut x = vals(rows * k, seed + 1, 2.0);
        x[0] = 50.0; // an outlier: other values in its block quantize small
        let (mut q, mut d) = (vec![0u8; (k / 32) * rows * 32], vec![0.0f32; (k / 32) * rows]);
        quantize_rows_q8(&x, rows, k, rows, 0, &mut q, &mut d);
        (panel, q, d)
    }

    #[test]
    fn q8_tiles_match_portable_bitwise() {
        for ks in sets() {
            for &k in &[32usize, 64, 1024, 4096] {
                let r = ks.q8_rows;
                let (panel, q, d) = q8_case(k, r, k as u32 + r as u32);
                let y0 = vals(r * PANEL, 5, 1.0);
                let mut got = y0.clone();
                (ks.tile_q8)(&q, &d, &panel, &mut got);
                // The portable tile takes four rows: run the rows in fours.
                let nb = k / 32;
                for j0 in (0..r).step_by(4) {
                    let (mut q4, mut d4) = (vec![0u8; nb * 4 * 32], vec![0.0f32; nb * 4]);
                    let mut y4 = vec![0.0f32; 4 * PANEL];
                    for j in 0..4.min(r - j0) {
                        for b in 0..nb {
                            q4[(b * 4 + j) * 32..(b * 4 + j + 1) * 32].copy_from_slice(&q[(b * r + j0 + j) * 32..(b * r + j0 + j + 1) * 32]);
                            d4[b * 4 + j] = d[b * r + j0 + j];
                        }
                        y4[j * PANEL..(j + 1) * PANEL].copy_from_slice(&y0[(j0 + j) * PANEL..(j0 + j + 1) * PANEL]);
                    }
                    (PORTABLE.tile_q8)(&q4, &d4, &panel, &mut y4);
                    for j in 0..4.min(r - j0) {
                        assert!(same(&got[(j0 + j) * PANEL..(j0 + j + 1) * PANEL], &y4[j * PANEL..(j + 1) * PANEL]), "{} k={} row {}: tile_q8", ks.name, k, j0 + j);
                    }
                }
            }
        }
    }

    fn kquant_rows(n: usize, k: usize, kind: usize, seed: u32) -> Vec<u8> {
        let mut next = rng(seed);
        let mut v = Vec::new();
        for _ in 0..n * k / QK_K {
            match kind {
                2 => {
                    for _ in 0..208 {
                        v.push((next() & 0xff) as u8);
                    }
                    v.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
                }
                1 => {
                    v.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
                    v.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5).to_le_bytes());
                    for _ in 0..172 {
                        v.push((next() & 0xff) as u8);
                    }
                }
                _ => {
                    v.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
                    v.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5).to_le_bytes());
                    for _ in 0..140 {
                        v.push((next() & 0xff) as u8);
                    }
                }
            }
        }
        let bs = match kind {
            0 => Q4K_BLOCK,
            1 => Q5K_BLOCK,
            _ => Q6K_BLOCK,
        };
        assert_eq!(v.len(), n * k / QK_K * bs);
        v
    }

    #[test]
    fn kquant_tiles_match_portable_bitwise() {
        for ks in sets() {
            for kind in 0..3 {
                for &k in &[256usize, 1280] {
                    let n = 11;
                    let bytes = kquant_rows(n, k, kind, k as u32 + kind as u32);
                    let nb = k / QK_K;
                    let plen = match kind {
                        0 => Q4K_PANEL_BYTES,
                        1 => Q5K_PANEL_BYTES,
                        _ => Q6K_PANEL_BYTES,
                    };
                    let mut panel = vec![0u8; nb * plen];
                    match kind {
                        0 => pack_panel_q4k(&bytes, n, k, 0, &mut panel),
                        1 => pack_panel_q5k(&bytes, n, k, 0, &mut panel),
                        _ => pack_panel_q6k(&bytes, n, k, 0, &mut panel),
                    }
                    let r = ks.qk_rows;
                    let mut x = vals(r * k, 3 + k as u32, 1.0);
                    x[k / 2] = -30.0;
                    let (mut xq, mut xd, mut xs) = (vec![0u8; nb * r * QK_K], vec![0.0f32; nb * r], vec![0i32; nb * r * 16]);
                    quantize_rows_q8k(&x, r, k, r, 0, &mut xq, &mut xd, &mut xs);
                    let y0 = vals(r * PANEL, 8, 1.0);
                    let mut got = y0.clone();
                    let mut want = y0.clone();
                    match kind {
                        0 => {
                            (ks.tile_q4k)(&xq, &xd, &xs, &panel, &mut got);
                            voxasr_core::kquant::tile_q4k_rows(r, &xq, &xd, &xs, &panel, &mut want);
                        }
                        1 => {
                            (ks.tile_q5k)(&xq, &xd, &xs, &panel, &mut got);
                            voxasr_core::kquant::tile_q5k_rows(r, &xq, &xd, &xs, &panel, &mut want);
                        }
                        _ => {
                            (ks.tile_q6k)(&xq, &xd, &xs, &panel, &mut got);
                            voxasr_core::kquant::tile_q6k_rows(r, &xq, &xd, &xs, &panel, &mut want);
                        }
                    }
                    assert!(same(&got, &want), "{} kind={} k={}", ks.name, kind, k);
                }
            }
        }
    }

    #[test]
    fn elementwise_match_portable_bitwise() {
        for ks in sets() {
            for &n in &[1usize, 3, 4, 7, 8, 9, 1000, 1027] {
                let mut x = vals(n, n as u32, 12.0);
                if n > 8 {
                    x[1] = 95.0;
                    x[2] = -95.0;
                    x[3] = f32::NAN;
                    x[4] = -0.0;
                    x[5] = 0.0;
                    x[6] = f32::INFINITY;
                    x[7] = f32::NEG_INFINITY;
                }
                let b = vals(n, 2 * n as u32, 1.0);
                let g = vals(n, 3 * n as u32, 2.0);
                for act in [Act::None, Act::Relu, Act::Silu, Act::Sigmoid, Act::Gelu] {
                    for (bias, acc) in [(None, 0.0f32), (Some(&b[..]), 0.0), (Some(&b[..]), 0.5)] {
                        let mut d1 = g.clone();
                        let mut d2 = g.clone();
                        (PORTABLE.epilogue)(&x, bias, act, acc, &mut d1);
                        (ks.epilogue)(&x, bias, act, acc, &mut d2);
                        assert!(same(&d1, &d2), "{} n={} {:?}: epilogue", ks.name, n, act);
                    }
                }
                let (mut o1, mut o2) = (vec![0.0f32; n], vec![0.0f32; n]);
                (PORTABLE.glu)(&x, &g, &mut o1);
                (ks.glu)(&x, &g, &mut o2);
                assert!(same(&o1, &o2), "{} n={}: glu", ks.name, n);
                let (mut y1, mut y2) = (x.clone(), x.clone());
                (PORTABLE.bn_silu)(&mut y1, &g, &b);
                (ks.bn_silu)(&mut y2, &g, &b);
                assert!(same(&y1, &y2), "{} n={}: bn_silu", ks.name, n);
                let (mut y1, mut y2) = (g.clone(), g.clone());
                (PORTABLE.mul_acc)(&x, &b, &mut y1);
                (ks.mul_acc)(&x, &b, &mut y2);
                assert!(same(&y1, &y2), "{} n={}: mul_acc", ks.name, n);
                let (mut y1, mut y2) = (g.clone(), g.clone());
                (PORTABLE.axpy)(0.37, &x, &mut y1);
                (ks.axpy)(0.37, &x, &mut y2);
                assert!(same(&y1, &y2), "{} n={}: axpy", ks.name, n);
                // exp_sum: the exps to the bit, the sum within rounding.
                let xf = vals(n, 5 * n as u32, 20.0);
                let (mut e1, mut e2) = (xf.clone(), xf.clone());
                let s1 = (PORTABLE.exp_sum)(&mut e1, 3.0);
                let s2 = (ks.exp_sum)(&mut e2, 3.0);
                assert!(same(&e1, &e2), "{} n={}: exp_sum values", ks.name, n);
                assert!((s1 - s2).abs() <= 1e-6 * s1.abs(), "{} n={}: exp_sum {} vs {}", ks.name, n, s1, s2);
                let (a, bb) = (vals(n, 7, 1.0), vals(n, 9, 1.0));
                let (d1, d2) = ((PORTABLE.dot)(&a, &bb), (ks.dot)(&a, &bb));
                assert!((d1 - d2).abs() <= 1e-5 * (1.0 + d1.abs()), "{} n={}: dot {} vs {}", ks.name, n, d1, d2);
            }
            for &n in &[8usize, 640, 1024, 1280, 1000, 7] {
                let x = vals(n, n as u32, 3.0);
                let (gm, bt) = (vals(n, 1, 1.0), vals(n, 2, 0.5));
                let (mut o1, mut o2) = (vec![0.0f32; n], vec![0.0f32; n]);
                (PORTABLE.layer_norm)(&x, &gm, &bt, 1e-5, &mut o1);
                (ks.layer_norm)(&x, &gm, &bt, 1e-5, &mut o2);
                assert!(close(&o2, &o1, 1e-5), "{} n={}: layer_norm", ks.name, n);
            }
        }
    }
}
