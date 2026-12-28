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
#[cfg(target_arch = "x86_64")]
mod matvec_q;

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

    fn all_supported_sets() -> Vec<&'static KernelSet> {
        let mut v = sets();
        #[cfg(target_arch = "x86_64")]
        if super::detect().avx512 {
            v.push(&super::avx512::SET_NO_VNNI);
        }
        v
    }

    #[test]
    fn kquant_tiles_match_reference() {
        use voxasr_core::kquant::{
            pack_panel_q4k, pack_panel_q5k, pack_panel_q6k, quantize_rows_q8k, tile_q4k_rows, tile_q5k_rows, tile_q6k_rows, Q4K_BLOCK, Q4K_PANEL_BYTES, Q5K_BLOCK, Q5K_PANEL_BYTES, Q6K_BLOCK, Q6K_PANEL_BYTES, QK_K,
        };
        for ks in all_supported_sets() {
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

    /// SIMD `quantize_rows_q8` and `quantize_rows_q8k` match the portable
    /// references bit for bit, including ties, negative max, zero blocks, and
    /// padded tail rows (`r >= t`).
    #[test]
    fn simd_activation_quantizers_match_portable_bitwise() {
        use voxasr_core::kernels::quantize_rows_q8 as q8_ref;
        use voxasr_core::kquant::{quantize_rows_q8k as q8k_ref, QK_K};

        let (t, k) = (15usize, 768usize);
        let mut s = 0x1234_5678u32;
        let mut next = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / (1u32 << 24) as f32) * 4.0 - 2.0
        };
        let mut x: Vec<f32> = (0..t * k).map(|_| next()).collect();
        // Zero super-block in row 1, blk 1.
        x[k + QK_K..k + 2 * QK_K].fill(0.0);
        // Tie between +3.5 and -3.5 in row 2, blk 0: first element wins.
        x[2 * k + 17] = -3.5;
        x[2 * k + 131] = 3.5;
        // Tie between +3.5 first, -3.5 second in row 3, blk 0.
        x[3 * k + 9] = 3.5;
        x[3 * k + 200] = -3.5;

        for ks in all_supported_sets() {
            // Q8_0
            for &rows in &[1usize, ks.q8_rows] {
                let nb = k / 32;
                let ntiles = (t + rows - 1) / rows;
                for b in 0..ntiles {
                    let (mut q0, mut d0) = (vec![0xa5u8; nb * rows * 32], vec![-1.0f32; nb * rows]);
                    let (mut q1, mut d1) = (vec![0x5au8; nb * rows * 32], vec![2.0f32; nb * rows]);
                    q8_ref(&x, t, k, rows, b, &mut q0, &mut d0);
                    (ks.quantize_rows_q8)(&x, t, k, rows, b, &mut q1, &mut d1);
                    assert_eq!(q0, q1, "{} quantize_rows_q8 q rows={} b={}", ks.name, rows, b);
                    assert!(d0.iter().zip(&d1).all(|(a, c)| a.to_bits() == c.to_bits()), "{} quantize_rows_q8 d rows={} b={}", ks.name, rows, b);
                }
            }
            // Q8_K
            for &rows in &[1usize, ks.qk_rows] {
                let nb = k / QK_K;
                let ntiles = (t + rows - 1) / rows;
                for b in 0..ntiles {
                    let (mut q0, mut d0, mut s0) = (vec![0xa5u8; nb * rows * QK_K], vec![-1.0f32; nb * rows], vec![-7i32; nb * rows * 16]);
                    let (mut q1, mut d1, mut s1) = (vec![0x5au8; nb * rows * QK_K], vec![2.0f32; nb * rows], vec![9i32; nb * rows * 16]);
                    q8k_ref(&x, t, k, rows, b, &mut q0, &mut d0, &mut s0);
                    (ks.quantize_rows_q8k)(&x, t, k, rows, b, &mut q1, &mut d1, &mut s1);
                    assert_eq!(q0, q1, "{} quantize_rows_q8k q rows={} b={}", ks.name, rows, b);
                    assert_eq!(s0, s1, "{} quantize_rows_q8k s rows={} b={}", ks.name, rows, b);
                    assert!(d0.iter().zip(&d1).all(|(a, c)| a.to_bits() == c.to_bits()), "{} quantize_rows_q8k d rows={} b={}", ks.name, rows, b);
                }
            }
        }
    }

    /// K-quant and Q8_0 multi-row tiles, 4-panel `matvec4` kernels, single-row
    /// Q8_K quantizer, and fast MHA agree with the portable reference across
    /// all supported x86 kernel sets.
    #[test]
    fn kquant_and_q8_tiles_and_matvecs_match_portable() {
        use voxasr_core::kernels::{pack_panel_q8, quantize_rows_q8, Q8_BLOCK_BYTES};
        use voxasr_core::kquant::{
            pack_panel_q4k, pack_panel_q5k, pack_panel_q6k, quantize_row_q8k, tile_q4k_rows, tile_q5k_rows, tile_q6k_rows, Q4K_BLOCK, Q4K_PANEL_BYTES, Q5K_BLOCK, Q5K_PANEL_BYTES, Q6K_BLOCK, Q6K_PANEL_BYTES, QK_K,
        };

        let (n, k) = (64usize, 768usize);
        let mut s = 0x9e37_79b9u32;
        let mut next = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 8
        };
        let nb_k = k / QK_K;
        let nb_8 = k / 32;
        let mut q4_raw = Vec::with_capacity(n * nb_k * Q4K_BLOCK);
        let mut q5_raw = Vec::with_capacity(n * nb_k * Q5K_BLOCK);
        let mut q6_raw = Vec::with_capacity(n * nb_k * Q6K_BLOCK);
        let mut q8_raw = Vec::with_capacity(n * nb_8 * 34);
        for _ in 0..n * nb_k {
            q4_raw.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
            q4_raw.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5).to_le_bytes());
            for _ in 0..140 {
                q4_raw.push((next() & 0xff) as u8);
            }
            q5_raw.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
            q5_raw.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5).to_le_bytes());
            for _ in 0..172 {
                q5_raw.push((next() & 0xff) as u8);
            }
            for _ in 0..208 {
                q6_raw.push((next() & 0xff) as u8);
            }
            q6_raw.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
        }
        for _ in 0..n * nb_8 {
            q8_raw.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
            for _ in 0..32 {
                // Include full signed range including -128 (0x80).
                q8_raw.push((next() & 0xff) as u8);
            }
        }
        let mut w4 = vec![0u8; 4 * nb_k * Q4K_PANEL_BYTES];
        let mut w5 = vec![0u8; 4 * nb_k * Q5K_PANEL_BYTES];
        let mut w6 = vec![0u8; 4 * nb_k * Q6K_PANEL_BYTES];
        let mut w8 = vec![0u8; 4 * nb_8 * Q8_BLOCK_BYTES];
        for p in 0..4 {
            pack_panel_q4k(&q4_raw, n, k, p, &mut w4[p * nb_k * Q4K_PANEL_BYTES..(p + 1) * nb_k * Q4K_PANEL_BYTES]);
            pack_panel_q5k(&q5_raw, n, k, p, &mut w5[p * nb_k * Q5K_PANEL_BYTES..(p + 1) * nb_k * Q5K_PANEL_BYTES]);
            pack_panel_q6k(&q6_raw, n, k, p, &mut w6[p * nb_k * Q6K_PANEL_BYTES..(p + 1) * nb_k * Q6K_PANEL_BYTES]);
            pack_panel_q8(&q8_raw, n, k, p, &mut w8[p * nb_8 * Q8_BLOCK_BYTES..(p + 1) * nb_8 * Q8_BLOCK_BYTES]);
        }
        let max_rows = 12usize;
        let x: Vec<f32> = (0..max_rows * k).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();

        // Reference matvec4 outputs from PORTABLE.
        let (mut xq1_k, mut xd1_k, mut xs1_k) = (vec![0u8; nb_k * QK_K], vec![0.0f32; nb_k], vec![0i32; nb_k * 16]);
        quantize_row_q8k(&x[..k], &mut xq1_k, &mut xd1_k, &mut xs1_k);
        let (mut xq1_8, mut xd1_8) = (vec![0u8; nb_8 * 32], vec![0.0f32; nb_8]);
        quantize_rows_q8(&x, 1, k, 1, 0, &mut xq1_8, &mut xd1_8);
        let (mut ref_mv4, mut ref_mv5, mut ref_mv6, mut ref_mv8) = (vec![0.0f32; 64], vec![0.0f32; 64], vec![0.0f32; 64], vec![0.0f32; 64]);
        (PORTABLE.matvec4_q4k)(&xq1_k, &xd1_k, &xs1_k, &w4, &mut ref_mv4);
        (PORTABLE.matvec4_q5k)(&xq1_k, &xd1_k, &xs1_k, &w5, &mut ref_mv5);
        (PORTABLE.matvec4_q6k)(&xq1_k, &xd1_k, &xs1_k, &w6, &mut ref_mv6);
        (PORTABLE.matvec4_q8)(&xq1_8, &xd1_8, &w8, &mut ref_mv8);

        let close = |a: &[f32], b: &[f32]| -> bool {
            a.iter().zip(b).all(|(&p, &q)| (p - q).abs() <= 1e-5 * (1.0 + p.abs().max(q.abs())))
        };

        for ks in all_supported_sets() {
            if let Some(qf) = ks.quantize_row_q8k {
                let mut q2 = vec![0u8; nb_k * QK_K];
                let mut d2 = vec![0.0f32; nb_k];
                let mut s2 = vec![0i32; nb_k * 16];
                qf(&x[..k], &mut q2, &mut d2, &mut s2);
                assert_eq!(q2, xq1_k, "{}: quantize_row_q8k q", ks.name);
                assert_eq!(s2, xs1_k, "{}: quantize_row_q8k s", ks.name);
                for (a, b) in d2.iter().zip(&xd1_k) {
                    assert_eq!(a.to_bits(), b.to_bits(), "{}: quantize_row_q8k d", ks.name);
                }
            }

            // matvec4_q4k, matvec4_q5k, matvec4_q6k, matvec4_q8
            let (mut got4, mut got5, mut got6, mut got8) = (vec![0.0f32; 64], vec![0.0f32; 64], vec![0.0f32; 64], vec![0.0f32; 64]);
            (ks.matvec4_q4k)(&xq1_k, &xd1_k, &xs1_k, &w4, &mut got4);
            (ks.matvec4_q5k)(&xq1_k, &xd1_k, &xs1_k, &w5, &mut got5);
            (ks.matvec4_q6k)(&xq1_k, &xd1_k, &xs1_k, &w6, &mut got6);
            (ks.matvec4_q8)(&xq1_8, &xd1_8, &w8, &mut got8);
            assert!(close(&got4, &ref_mv4), "{} matvec4_q4k mismatch", ks.name);
            assert!(close(&got5, &ref_mv5), "{} matvec4_q5k mismatch", ks.name);
            assert!(close(&got6, &ref_mv6), "{} matvec4_q6k mismatch", ks.name);
            assert!(close(&got8, &ref_mv8), "{} matvec4_q8 mismatch", ks.name);

            // tile_q4k, tile_q5k and tile_q6k with non-zero initial accumulator
            let r = ks.qk_rows;
            let (mut xq, mut xd, mut xs) = (vec![0u8; nb_k * r * QK_K], vec![0.0f32; nb_k * r], vec![0i32; nb_k * r * 16]);
            (ks.quantize_rows_q8k)(&x, r, k, r, 0, &mut xq, &mut xd, &mut xs);
            let init: Vec<f32> = (0..r * PANEL).map(|i| (i as f32) * 0.03 - 1.5).collect();
            let (mut y4_got, mut y4_ref) = (init.clone(), init.clone());
            let (mut y5_got, mut y5_ref) = (init.clone(), init.clone());
            let (mut y6_got, mut y6_ref) = (init.clone(), init.clone());
            (ks.tile_q4k)(&xq, &xd, &xs, &w4[..nb_k * Q4K_PANEL_BYTES], &mut y4_got);
            tile_q4k_rows(r, &xq, &xd, &xs, &w4[..nb_k * Q4K_PANEL_BYTES], &mut y4_ref);
            assert!(close(&y4_got, &y4_ref), "{} tile_q4k mismatch", ks.name);
            (ks.tile_q5k)(&xq, &xd, &xs, &w5[..nb_k * Q5K_PANEL_BYTES], &mut y5_got);
            tile_q5k_rows(r, &xq, &xd, &xs, &w5[..nb_k * Q5K_PANEL_BYTES], &mut y5_ref);
            assert!(close(&y5_got, &y5_ref), "{} tile_q5k mismatch", ks.name);
            (ks.tile_q6k)(&xq, &xd, &xs, &w6[..nb_k * Q6K_PANEL_BYTES], &mut y6_got);
            tile_q6k_rows(r, &xq, &xd, &xs, &w6[..nb_k * Q6K_PANEL_BYTES], &mut y6_ref);
            assert!(close(&y6_got, &y6_ref), "{} tile_q6k mismatch", ks.name);

            // tile_q8: row 0 matches matvec4_q8 panel 0 when starting from zero
            let r8 = ks.q8_rows;
            let (mut xq8, mut xd8) = (vec![0u8; nb_8 * r8 * 32], vec![0.0f32; nb_8 * r8]);
            (ks.quantize_rows_q8)(&x, r8, k, r8, 0, &mut xq8, &mut xd8);
            let mut y8_got = vec![0.0f32; r8 * PANEL];
            (ks.tile_q8)(&xq8, &xd8, &w8[..nb_8 * Q8_BLOCK_BYTES], &mut y8_got);
            assert!(close(&y8_got[..PANEL], &ref_mv8[..PANEL]), "{} tile_q8 row 0 mismatch", ks.name);

            if let Some(fast) = ks.mha_row_fast {
                let (hi, stride, off) = (73usize, 1040usize, 256usize);
                let q: Vec<f32> = (0..128).map(|i| ((i * 19 % 97) as f32 - 48.0) * 0.02).collect();
                let kv: Vec<f32> = (0..hi * stride).map(|i| ((i * 13 % 89) as f32 - 44.0) * 0.02).collect();
                let vv: Vec<f32> = (0..hi * stride).map(|i| ((i * 7 % 83) as f32 - 41.0) * 0.02).collect();
                let mut out_fast = vec![0.0f32; 128];
                assert!(fast(&q, &kv, &vv, stride, off, hi, ks.exp_sum, &mut out_fast));
                let mut out_ref = vec![0.0f32; 128];
                let scale = 1.0 / (128.0f32).sqrt();
                let mut sc = vec![0.0f32; hi];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..hi {
                    let v = (ks.dot)(&q, &kv[j * stride + off..j * stride + off + 128]) * scale;
                    sc[j] = v;
                    if v > mx {
                        mx = v;
                    }
                }
                let tot = (ks.exp_sum)(&mut sc, mx);
                for j in 0..hi {
                    (ks.axpy)(sc[j], &vv[j * stride + off..j * stride + off + 128], &mut out_ref);
                }
                for e in 0..128 {
                    out_ref[e] *= 1.0 / tot;
                    assert_eq!(out_fast[e].to_bits(), out_ref[e].to_bits(), "{} mha_row_fast [{}]", ks.name, e);
                }
            }
        }
    }
}
