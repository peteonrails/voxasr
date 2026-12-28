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
    #[allow(unused_mut)]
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

    /// The Q8_0 decoder paths likewise: `matvec4_q8w` equals `matvec4_f32`
    /// on the dequantized weights (`q * d`, as `gguf::to_f32` computes it),
    /// and each row of `tile_q8w` equals `matvec4`.
    #[test]
    fn q8_decoder_kernels_match_f32_bitwise() {
        for ks in sets() {
            for &k in &[32usize, 640, 1280] {
                let mut s = k as u32 * 17 + 3;
                let mut next = move || {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    s >> 8
                };
                let q: Vec<i8> = (0..4 * k * PANEL).map(|_| (next() & 0xff) as u8 as i8).collect();
                let d: Vec<f32> = (0..4 * (k / 32) * PANEL).map(|_| f16_to_f32(f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-6))).collect();
                let x: Vec<f32> = (0..k).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
                // The f32 panels: weight (c, l) of panel p is q * d of its block.
                let mut wide = vec![0.0f32; 4 * k * PANEL];
                for p in 0..4 {
                    for c in 0..k {
                        for l in 0..PANEL {
                            let i = (p * k + c) * PANEL + l;
                            wide[i] = d[(p * (k / 32) + c / 32) * PANEL + l] * (q[i] as f32);
                        }
                    }
                }
                let mut a = vec![0.0f32; 4 * PANEL];
                let mut b = vec![0.0f32; 4 * PANEL];
                (ks.matvec4_f32)(&x, &wide, &mut a);
                (ks.matvec4_q8w)(&x, &q, &d, &mut b);
                assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "{} k={}: matvec4_q8w", ks.name, k);
                let r = ks.tile_rows;
                for p in 0..4 {
                    let (pq, pd) = (&q[p * k * PANEL..(p + 1) * k * PANEL], &d[p * (k / 32) * PANEL..(p + 1) * (k / 32) * PANEL]);
                    let mut xw = vec![0.0f32; k * r];
                    for c in 0..k {
                        for j in 0..r {
                            xw[c * r + j] = if j == 0 { x[c] } else { x[(c + j) % k] * 0.25 };
                        }
                    }
                    let mut y = vec![0.0f32; r * PANEL];
                    (ks.tile_q8w)(&xw, pq, pd, &mut y);
                    let want = &a[p * PANEL..(p + 1) * PANEL];
                    assert!(y[..PANEL].iter().zip(want).all(|(p, q)| p.to_bits() == q.to_bits()), "{} k={}: tile_q8w row", ks.name, k);
                }
            }
        }
    }

    /// `pack_panel_q8w` puts each weight where `matvec4_q8w` reads it.
    #[test]
    fn q8w_packing_dequantizes_like_to_f32() {
        use voxasr_core::kernels::pack_panel_q8w;
        let (n, k) = (20usize, 64usize);
        let mut bytes = Vec::new();
        let mut want = vec![0.0f32; n * k];
        for r in 0..n {
            for b in 0..k / 32 {
                let dh = f32_to_f16(0.01 * (r + b + 1) as f32);
                bytes.extend_from_slice(&dh.to_le_bytes());
                for i in 0..32 {
                    let v = ((r * 7 + b * 3 + i * 5) % 255) as i32 - 127;
                    bytes.push(v as i8 as u8);
                    want[r * k + b * 32 + i] = f16_to_f32(dh) * (v as f32);
                }
            }
        }
        for p in 0..2 {
            let mut q = vec![0i8; k * PANEL];
            let mut d = vec![0.0f32; (k / 32) * PANEL];
            pack_panel_q8w(&bytes, n, k, p, Some(&mut q), Some(&mut d));
            for c in 0..k {
                for l in 0..PANEL {
                    let r = p * PANEL + l;
                    let got = q[c * PANEL + l] as f32 * d[(c / 32) * PANEL + l];
                    let w = if r < n { want[r * k + c] } else { 0.0 };
                    assert_eq!(got.to_bits(), w.to_bits(), "row {} col {}", r, c);
                }
            }
        }
    }

    #[test]
    fn kquant_tiles_match_reference() {
        use voxasr_core::kquant::{
            pack_panel_q4k, pack_panel_q5k, pack_panel_q6k, quantize_rows_q8k, tile_q4k_rows, tile_q5k_rows, tile_q6k_rows, Q4K_BLOCK, Q4K_PANEL_BYTES, Q5K_BLOCK, Q5K_PANEL_BYTES, Q6K_BLOCK, Q6K_PANEL_BYTES, QK_K,
        };
        for ks in sets() {
            for kind in 0..3 {
                for &k in &[256usize, 1280] {
                    let n = 11;
                    let mut s = (k as u32 + kind as u32) * 31 + 7;
                    let mut next = move || {
                        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                        s >> 8
                    };
                    let mut bytes = Vec::new();
                    for _ in 0..n * k / QK_K {
                        match kind {
                            2 => {
                                for _ in 0..208 {
                                    bytes.push((next() & 0xff) as u8);
                                }
                                bytes.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
                            }
                            1 => {
                                bytes.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
                                bytes.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5).to_le_bytes());
                                for _ in 0..172 {
                                    bytes.push((next() & 0xff) as u8);
                                }
                            }
                            _ => {
                                bytes.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
                                bytes.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5).to_le_bytes());
                                for _ in 0..140 {
                                    bytes.push((next() & 0xff) as u8);
                                }
                            }
                        }
                    }
                    let bs = match kind {
                        0 => Q4K_BLOCK,
                        1 => Q5K_BLOCK,
                        _ => Q6K_BLOCK,
                    };
                    assert_eq!(bytes.len(), n * k / QK_K * bs);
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
                    let mut x: Vec<f32> = (0..r * k).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
                    x[k / 2] = -30.0;
                    let (mut xq, mut xd, mut xs) = (vec![0u8; nb * r * QK_K], vec![0.0f32; nb * r], vec![0i32; nb * r * 16]);
                    quantize_rows_q8k(&x, r, k, r, 0, &mut xq, &mut xd, &mut xs);
                    let y0: Vec<f32> = (0..r * PANEL).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
                    let mut got = y0.clone();
                    let mut want = y0.clone();
                    match kind {
                        0 => {
                            (ks.tile_q4k)(&xq, &xd, &xs, &panel, &mut got);
                            tile_q4k_rows(r, &xq, &xd, &xs, &panel, &mut want);
                        }
                        1 => {
                            (ks.tile_q5k)(&xq, &xd, &xs, &panel, &mut got);
                            tile_q5k_rows(r, &xq, &xd, &xs, &panel, &mut want);
                        }
                        _ => {
                            (ks.tile_q6k)(&xq, &xd, &xs, &panel, &mut got);
                            tile_q6k_rows(r, &xq, &xd, &xs, &panel, &mut want);
                        }
                    }
                    for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                        assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "{} kind={} k={} idx={}: {} vs {}", ks.name, kind, k, i, a, b);
                    }
                }
            }
        }
    }
}
