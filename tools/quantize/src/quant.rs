//! Block quantizers (`F16`, `Q8_0`, `Q4_K`, `Q6_K`) matching `voxasr-core`'s
//! `gguf.rs` and `kquant.rs` layouts, plus round-trip dequantization and
//! cosine similarity verification.

use voxasr_core::gguf::{f16_to_f32, TYPE_F16, TYPE_F32, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};
use voxasr_core::kernels::f32_to_f16;
use voxasr_core::kquant::{dequant_q4k, dequant_q6k, Q4K_BLOCK, Q6K_BLOCK, QK_K};

pub const Q8_0_BLOCK: usize = 34;

pub fn dtype_name(dtype: u32) -> &'static str {
    match dtype {
        TYPE_F32 => "F32",
        TYPE_F16 => "F16",
        TYPE_Q8_0 => "Q8_0",
        TYPE_Q4_K => "Q4_K",
        TYPE_Q6_K => "Q6_K",
        _ => "UNKNOWN",
    }
}

pub fn quantize_f32(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &x in src {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn quantize_f16(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &x in src {
        out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
    }
    out
}

/// Quantize `src` (`src.len() % 32 == 0`) to `Q8_0` blocks (34 bytes per 32
/// values: f16 scale + 32 x i8).
pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    assert!(
        src.len().is_multiple_of(32),
        "Q8_0 requires element count divisible by 32"
    );
    let mut out = Vec::with_capacity((src.len() / 32) * Q8_0_BLOCK);
    for blk in src.as_chunks::<32>().0 {
        let mut amax = 0.0f32;
        for &x in blk {
            let a = x.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            out.extend_from_slice(&[0u8; Q8_0_BLOCK]);
            continue;
        }
        let d_f16 = f32_to_f16(amax / 127.0);
        let d = f16_to_f32(d_f16);
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &x in blk {
            let q = (x * id).round_ties_even().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Fit an affine 4-bit quantization `(scale, off)` with `scale >= 0, off >= 0`
/// representing `x[i] ~= scale * q_i - off` (`q_i in 0..=15`) over 32 values.
fn fit_q4k_subblock(x: &[f32]) -> (f32, f32) {
    let mut min_v = 0.0f32;
    let mut max_v = f32::NEG_INFINITY;
    for &v in x {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    if max_v < min_v {
        max_v = min_v;
    }
    let span = max_v - min_v;
    if span == 0.0 || !span.is_finite() {
        return (0.0, (-min_v).max(0.0));
    }
    let mut scale = span / 15.0;
    let mut off = -min_v;

    let mse = |s: f32, o: f32| -> f64 {
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        let mut err = 0.0f64;
        for &v in x {
            let q = ((v + o) * inv).round_ties_even().clamp(0.0, 15.0);
            let diff = (s * q - o - v) as f64;
            err += diff * diff;
        }
        err
    };

    let mut best_err = mse(scale, off);
    for _ in 0..2 {
        if scale <= 0.0 {
            break;
        }
        let inv = 1.0 / scale;
        let mut sum_q = 0.0f64;
        let mut sum_q2 = 0.0f64;
        let mut sum_x = 0.0f64;
        let mut sum_qx = 0.0f64;
        for &v in x {
            let q = ((v + off) * inv).round_ties_even().clamp(0.0, 15.0) as f64;
            let xf = v as f64;
            sum_q += q;
            sum_q2 += q * q;
            sum_x += xf;
            sum_qx += q * xf;
        }
        let n = x.len() as f64;
        let det = n * sum_q2 - sum_q * sum_q;
        if det <= 1e-12 {
            break;
        }
        let ns = ((n * sum_qx - sum_q * sum_x) / det).max(0.0) as f32;
        let no = ((ns as f64 * sum_q - sum_x) / n).max(0.0) as f32;
        if !ns.is_finite() || !no.is_finite() {
            break;
        }
        let err = mse(ns, no);
        if err < best_err {
            best_err = err;
            scale = ns;
            off = no;
        } else {
            break;
        }
    }

    (scale, off)
}

/// Quantize `src` (`src.len() % 256 == 0`) to `Q4_K` super-blocks (144 bytes
/// per 256 values: f16 `d`, f16 `dmin`, 12-byte packed 6-bit sub-block
/// scales/mins, 128-byte packed 4-bit nibbles).
pub fn quantize_q4_k(src: &[f32]) -> Vec<u8> {
    assert!(
        src.len().is_multiple_of(QK_K),
        "Q4_K requires element count divisible by 256"
    );
    let nb = src.len() / QK_K;
    let mut out = vec![0u8; nb * Q4K_BLOCK];

    for (b, blk_in) in src.as_chunks::<QK_K>().0.iter().enumerate() {
        let blk_out = &mut out[b * Q4K_BLOCK..(b + 1) * Q4K_BLOCK];

        let mut scales = [0.0f32; 8];
        let mut mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..8 {
            let (s, m) = fit_q4k_subblock(&blk_in[32 * j..32 * (j + 1)]);
            scales[j] = s;
            mins[j] = m;
            if s > max_scale {
                max_scale = s;
            }
            if m > max_min {
                max_min = m;
            }
        }

        let d_f16 = if max_scale > 0.0 { f32_to_f16(max_scale / 63.0) } else { 0 };
        let dmin_f16 = if max_min > 0.0 { f32_to_f16(max_min / 63.0) } else { 0 };
        let d = f16_to_f32(d_f16);
        let dmin = f16_to_f32(dmin_f16);

        blk_out[0..2].copy_from_slice(&d_f16.to_le_bytes());
        blk_out[2..4].copy_from_slice(&dmin_f16.to_le_bytes());

        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        for j in 0..8 {
            ls[j] = if d > 0.0 {
                (scales[j] / d).round_ties_even().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            lm[j] = if dmin > 0.0 {
                (mins[j] / dmin).round_ties_even().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }

        // Pack 6-bit scales and mins into 12 bytes matching `kquant::scale_min_k4`.
        let sc = &mut blk_out[4..16];
        for j in 0..4 {
            sc[j] = (ls[j] & 63) | ((ls[j + 4] >> 4) << 6);
            sc[j + 4] = (lm[j] & 63) | ((lm[j + 4] >> 4) << 6);
            sc[j + 8] = (ls[j + 4] & 0xf) | ((lm[j + 4] & 0xf) << 4);
        }

        // Quantize each sub-block against its actual reconstructed (d1, mm1).
        let mut ql = [0u8; QK_K];
        for j in 0..8 {
            let d1 = d * ls[j] as f32;
            let mm1 = dmin * lm[j] as f32;
            let inv = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            for l in 0..32 {
                let v = blk_in[32 * j + l];
                ql[32 * j + l] = if d1 > 0.0 {
                    ((v + mm1) * inv).round_ties_even().clamp(0.0, 15.0) as u8
                } else {
                    0
                };
            }
        }

        // Pack nibbles matching `kquant::dequant_q4k`: low nibble = sub-block 2c, high = 2c+1.
        let qs = &mut blk_out[16..144];
        for c in 0..4 {
            for l in 0..32 {
                qs[32 * c + l] = (ql[64 * c + l] & 0xf) | ((ql[64 * c + 32 + l] & 0xf) << 4);
            }
        }
    }

    out
}

/// Fit a symmetric 6-bit scale `s` representing `x[i] ~= s * q_i`
/// (`q_i in -32..=31`) over 16 values.
fn fit_q6k_subblock(x: &[f32]) -> f32 {
    let mut amax = 0.0f32;
    let mut max_v = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
            max_v = v;
        }
    }
    if amax == 0.0 || !amax.is_finite() {
        return 0.0;
    }
    let mut s = max_v / -32.0;

    let mse = |scale: f32| -> f64 {
        let inv = 1.0 / scale;
        let mut err = 0.0f64;
        for &v in x {
            let q = (v * inv).round_ties_even().clamp(-32.0, 31.0);
            let diff = (scale * q - v) as f64;
            err += diff * diff;
        }
        err
    };

    let best_err = mse(s);
    let inv = 1.0 / s;
    let mut sum_qx = 0.0f64;
    let mut sum_q2 = 0.0f64;
    for &v in x {
        let q = (v * inv).round_ties_even().clamp(-32.0, 31.0) as f64;
        sum_qx += q * v as f64;
        sum_q2 += q * q;
    }
    if sum_q2 > 0.0 {
        let s_new = (sum_qx / sum_q2) as f32;
        if s_new != 0.0 && s_new.is_finite() && mse(s_new) < best_err {
            s = s_new;
        }
    }
    s
}

/// Quantize `src` (`src.len() % 256 == 0`) to `Q6_K` super-blocks (210 bytes
/// per 256 values: 128-byte `ql`, 64-byte `qh`, 16-byte `i8` scales, f16 `d`).
pub fn quantize_q6_k(src: &[f32]) -> Vec<u8> {
    assert!(
        src.len().is_multiple_of(QK_K),
        "Q6_K requires element count divisible by 256"
    );
    let nb = src.len() / QK_K;
    let mut out = vec![0u8; nb * Q6K_BLOCK];

    for (b, blk_in) in src.as_chunks::<QK_K>().0.iter().enumerate() {
        let blk_out = &mut out[b * Q6K_BLOCK..(b + 1) * Q6K_BLOCK];

        let mut sub_scales = [0.0f32; 16];
        let mut max_abs_sc = 0.0f32;
        for j in 0..16 {
            let s = fit_q6k_subblock(&blk_in[16 * j..16 * (j + 1)]);
            sub_scales[j] = s;
            if s.abs() > max_abs_sc {
                max_abs_sc = s.abs();
            }
        }

        let d_f16 = if max_abs_sc > 0.0 { f32_to_f16(max_abs_sc / 127.0) } else { 0 };
        let d = f16_to_f32(d_f16);

        let mut sc = [0i8; 16];
        for j in 0..16 {
            sc[j] = if d != 0.0 {
                (sub_scales[j] / d).round_ties_even().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
        }

        // Quantize elements against actual reconstructed `d * sc[j]`.
        let mut qu = [32u8; QK_K];
        for j in 0..16 {
            let ds = d * sc[j] as f32;
            if ds == 0.0 {
                continue;
            }
            let inv = 1.0 / ds;
            for l in 0..16 {
                let q = (blk_in[16 * j + l] * inv).round_ties_even().clamp(-32.0, 31.0) as i32;
                qu[16 * j + l] = (q + 32) as u8;
            }
        }

        // Pack ql (128 bytes) and qh (64 bytes) matching `kquant::q6k_raw`.
        let (ql, rest) = blk_out.split_at_mut(128);
        let (qh, tail) = rest.split_at_mut(64);
        for half_ in 0..2 {
            for l in 0..32 {
                let q0 = qu[128 * half_ + l];
                let q1 = qu[128 * half_ + 32 + l];
                let q2 = qu[128 * half_ + 64 + l];
                let q3 = qu[128 * half_ + 96 + l];
                ql[64 * half_ + l] = (q0 & 0xf) | ((q2 & 0xf) << 4);
                ql[64 * half_ + 32 + l] = (q1 & 0xf) | ((q3 & 0xf) << 4);
                qh[32 * half_ + l] = ((q0 >> 4) & 3)
                    | (((q1 >> 4) & 3) << 2)
                    | (((q2 >> 4) & 3) << 4)
                    | (((q3 >> 4) & 3) << 6);
            }
        }

        for j in 0..16 {
            tail[j] = sc[j] as u8;
        }
        tail[16..18].copy_from_slice(&d_f16.to_le_bytes());
    }

    out
}

pub fn quantize_tensor(src: &[f32], dtype: u32) -> Result<Vec<u8>, String> {
    match dtype {
        TYPE_F32 => Ok(quantize_f32(src)),
        TYPE_F16 => Ok(quantize_f16(src)),
        TYPE_Q8_0 => Ok(quantize_q8_0(src)),
        TYPE_Q4_K => Ok(quantize_q4_k(src)),
        TYPE_Q6_K => Ok(quantize_q6_k(src)),
        _ => Err(format!("unsupported target dtype {}", dtype)),
    }
}

/// Dequantize a quantized byte slice back to `f32` using `voxasr-core`'s
/// exact dequantizers (`dequant_q4k`, `dequant_q6k`, `f16_to_f32`).
pub fn dequantize_bytes(bytes: &[u8], dtype: u32, n: usize) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; n];
    match dtype {
        TYPE_F32 => {
            for (i, ch) in bytes.as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes(*ch);
            }
        }
        TYPE_F16 => {
            for (i, ch) in bytes.as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes(*ch));
            }
        }
        TYPE_Q8_0 => {
            for (blk, ch) in bytes.as_chunks::<Q8_0_BLOCK>().0.iter().enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                for i in 0..32 {
                    out[32 * blk + i] = d * (ch[2 + i] as i8) as f32;
                }
            }
        }
        TYPE_Q4_K => {
            for (blk, ch) in bytes.as_chunks::<Q4K_BLOCK>().0.iter().enumerate() {
                dequant_q4k(ch, &mut out[QK_K * blk..QK_K * (blk + 1)]);
            }
        }
        TYPE_Q6_K => {
            for (blk, ch) in bytes.as_chunks::<Q6K_BLOCK>().0.iter().enumerate() {
                dequant_q6k(ch, &mut out[QK_K * blk..QK_K * (blk + 1)]);
            }
        }
        _ => return Err(format!("unsupported dtype {}", dtype)),
    }
    Ok(out)
}

/// Cosine similarity between two slices of equal length, in `[-1.0, 1.0]`.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
}
