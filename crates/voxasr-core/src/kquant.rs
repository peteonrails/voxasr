//! ggml's K-quants (Q4_K, Q5_K, Q6_K): block layouts, dequantization, the Q8_K
//! activation quantization the integer products use, and the CPU panel
//! layouts.
//!
//! Block layouts and the dequantizations follow ggml (MIT, ggml-org):
//! `block_q4_K` / `block_q5_K` / `block_q6_K` / `block_q8_K` in
//! `ggml-common.h`, `get_scale_min_k4`, `dequantize_row_q4_K`,
//! `dequantize_row_q5_K`, `dequantize_row_q6_K` and `quantize_row_q8_K_ref`
//! in `ggml-quants.c`. Every super-block holds 256 values of one row.
//!
//! - Q4_K (144 bytes): f16 `d`, f16 `dmin`, 12 bytes of 6-bit scales and
//!   mins for 8 sub-blocks of 32, 128 bytes of nibbles. Value `i` of
//!   64-chunk `c` is `d * sc - dmin * m` of sub-block `2c` (low nibbles of
//!   bytes `32c..32c+32`) or `2c+1` (their high nibbles).
//! - Q5_K (176 bytes): f16 `d`, f16 `dmin`, 12 bytes of 6-bit scales and
//!   mins for 8 sub-blocks of 32, 32 bytes of high bits (`qh[l]` bit `j`
//!   holds bit 4 of element `32j + l`), 128 bytes of low nibbles (`qs`,
//!   same layout as Q4_K). Value is `d * sc * q - dmin * m`, q in 0..32.
//! - Q6_K (210 bytes): 128 bytes of low nibbles, 64 bytes of high 2-bit
//!   pairs, 16 int8 scales (one per 16 values), f16 `d`. Value is
//!   `d * sc * (q - 32)`, q in 0..64.
//! - Q8_K (activations): per row and 256 values, `iscale = -127 / max`
//!   (`max` the value of largest magnitude, the first one found),
//!   `q = min(127, round(iscale * x))`, `d = 1 / iscale`, plus the sum of
//!   each 16 quants.
//!
//! The CPU kernels take weights repacked per panel of 16 output columns and
//! per super-block (see `pack_panel_q4k`, `pack_panel_q5k`, `pack_panel_q6k`)
//! and Q8_K activations, and compute each super-block's dot product in
//! integers, exactly, before two (Q4_K, Q5_K) or one (Q6_K) multiply-add
//! in f32.

use crate::kernels::{f16_to_f32, PANEL};

pub const QK_K: usize = 256;
pub const Q4K_BLOCK: usize = 144;
pub const Q5K_BLOCK: usize = 176;
pub const Q6K_BLOCK: usize = 210;

/// Bytes of one Q4_K panel super-block: `D` [16] f32, `M` [16] f32, scales
/// [8][16] u8, mins [8][16] u8, then the nibbles: per sub-block `j` four
/// 64-byte vectors, byte `4l + e` of vector `v` holding value `32j + 4v + e`
/// of column `l` in its low nibble and value `32j + 16 + 4v + e` in its high
/// nibble.
pub const Q4K_PANEL_BYTES: usize = 64 + 64 + 128 + 128 + 8 * 4 * 64;
/// Bytes of one Q5_K panel super-block: `D` [16] f32, `M` [16] f32, scales
/// [8][16] u8, mins [8][16] u8 (identical header to Q4_K), then the values
/// `q` (0..32, unsigned) per sub-block `j` of 32: eight 64-byte vectors,
/// byte `4l + e` of vector `v` holding value `32j + 4v + e` of column `l`.
pub const Q5K_PANEL_BYTES: usize = 64 + 64 + 128 + 128 + 8 * 8 * 64;
/// Bytes of one Q6_K panel super-block: `D` [16] f32, scales [16][16] i8,
/// then the values `q` (0..64, unsigned) per sub-block `j` of 16: four
/// 64-byte vectors, byte `4l + e` of vector `v` holding value `16j + 4v + e`
/// of column `l`.
pub const Q6K_PANEL_BYTES: usize = 64 + 256 + 16 * 4 * 64;

#[inline(always)]
fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32((b[at] as u16) | ((b[at + 1] as u16) << 8))
}

/// ggml's `get_scale_min_k4`: the 6-bit scale and min of sub-block `j` (0..8).
#[inline(always)]
pub fn scale_min_k4(j: usize, s: &[u8]) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        (
            (s[j + 4] & 0xf) | ((s[j - 4] >> 6) << 4),
            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
        )
    }
}

/// The 256 values of a Q4_K block, as `dequantize_row_q4_K` computes them.
pub fn dequant_q4k(blk: &[u8], out: &mut [f32]) {
    let d = half(blk, 0);
    let dmin = half(blk, 2);
    let sc = &blk[4..16];
    let q = &blk[16..144];
    for c in 0..4 {
        let (s0, m0) = scale_min_k4(2 * c, sc);
        let (s1, m1) = scale_min_k4(2 * c + 1, sc);
        let (d1, mm1) = (d * s0 as f32, dmin * m0 as f32);
        let (d2, mm2) = (d * s1 as f32, dmin * m1 as f32);
        for l in 0..32 {
            out[64 * c + l] = d1 * (q[32 * c + l] & 0xf) as f32 - mm1;
            out[64 * c + 32 + l] = d2 * (q[32 * c + l] >> 4) as f32 - mm2;
        }
    }
}

/// Value `i` (0..256) of a Q5_K block as an unsigned 5-bit `q` (0..32; the
/// value is `d * sc[i / 32] * q - dmin * m[i / 32]`).
#[inline(always)]
pub fn q5k_raw(blk: &[u8], i: usize) -> u8 {
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let j = i >> 5;
    let l = i & 31;
    let q = qs[32 * (j >> 1) + l];
    let lo = if (j & 1) == 0 { q & 0xf } else { q >> 4 };
    let hi = ((qh[l] >> j) & 1) << 4;
    lo | hi
}

/// The 256 values of a Q5_K block, as `dequantize_row_q5_K` computes them.
pub fn dequant_q5k(blk: &[u8], out: &mut [f32]) {
    let d = half(blk, 0);
    let dmin = half(blk, 2);
    let sc = &blk[4..16];
    for j in 0..8 {
        let (s, m) = scale_min_k4(j, sc);
        let dj = d * s as f32;
        let mj = dmin * m as f32;
        for l in 0..32 {
            out[32 * j + l] = dj * q5k_raw(blk, 32 * j + l) as f32 - mj;
        }
    }
}

/// Value `i` (0..256) of a Q6_K block as an unsigned 6-bit `q` (the value
/// is `d * sc[i / 16] * (q - 32)`).
#[inline(always)]
pub fn q6k_raw(blk: &[u8], i: usize) -> u8 {
    let (ql, qh) = (&blk[0..128], &blk[128..192]);
    let half_ = i / 128;
    let r = i % 128;
    let quarter = r / 32;
    let l = r % 32;
    let lo = match quarter {
        0 => ql[64 * half_ + l] & 0xf,
        1 => ql[64 * half_ + 32 + l] & 0xf,
        2 => ql[64 * half_ + l] >> 4,
        _ => ql[64 * half_ + 32 + l] >> 4,
    };
    let hi = (qh[32 * half_ + l] >> (2 * quarter)) & 3;
    lo | (hi << 4)
}

/// The 256 values of a Q6_K block, as `dequantize_row_q6_K` computes them
/// (`d * sc` first, then times `q - 32`).
pub fn dequant_q6k(blk: &[u8], out: &mut [f32]) {
    let d = half(blk, 208);
    for i in 0..QK_K {
        let sc = blk[192 + i / 16] as i8;
        let q = q6k_raw(blk, i) as i32 - 32;
        out[i] = d * sc as f32 * q as f32;
    }
}

/// Q8_K quantization of rows `b * rows ..` of `x` (`[t][k]`, `k` a multiple
/// of 256), as ggml's `quantize_row_q8_K_ref`. Writes `q` (int8 bits) as
/// `[k / 256][rows][256]`, `d` as `[k / 256][rows]`, and the sums of each
/// 16 quants as `s` `[k / 256][rows][16]`; zero rows past `t`.
pub fn quantize_rows_q8k(
    x: &[f32],
    t: usize,
    k: usize,
    rows: usize,
    b: usize,
    q: &mut [u8],
    d: &mut [f32],
    s: &mut [i32],
) {
    let nb = k / QK_K;
    for blk in 0..nb {
        for j in 0..rows {
            let r = b * rows + j;
            let at = blk * rows + j;
            let qo = &mut q[at * QK_K..(at + 1) * QK_K];
            let so = &mut s[at * 16..(at + 1) * 16];
            if r >= t {
                qo.fill(0);
                so.fill(0);
                d[at] = 0.0;
                continue;
            }
            let src = &x[r * k + blk * QK_K..r * k + (blk + 1) * QK_K];
            let mut amax = 0.0f32;
            let mut max = 0.0f32;
            for &v in src {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            if amax == 0.0 {
                qo.fill(0);
                so.fill(0);
                d[at] = 0.0;
                continue;
            }
            let iscale = -127.0 / max;
            for i in 0..QK_K {
                let v = (iscale * src[i]).round_ties_even() as i32;
                qo[i] = v.min(127) as i8 as u8;
            }
            for g in 0..16 {
                let mut sum = 0i32;
                for i in 0..16 {
                    sum += qo[16 * g + i] as i8 as i32;
                }
                so[g] = sum;
            }
            d[at] = 1.0 / iscale;
        }
    }
}

/// One row of `x` (`k` values, a multiple of 256) quantized to Q8_K.
pub fn quantize_row_q8k(x: &[f32], q: &mut [u8], d: &mut [f32], s: &mut [i32]) {
    let nb = x.len() / QK_K;
    for blk in 0..nb {
        let src = &x[blk * QK_K..(blk + 1) * QK_K];
        let qo = &mut q[blk * QK_K..(blk + 1) * QK_K];
        let so = &mut s[blk * 16..(blk + 1) * 16];
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in src {
            let a = v.abs();
            if a > amax {
                amax = a;
                max = v;
            }
        }
        if amax == 0.0 {
            qo.fill(0);
            so.fill(0);
            d[blk] = 0.0;
            continue;
        }
        let iscale = -127.0 / max;
        for g in 0..16 {
            let mut sum = 0i32;
            for i in 0..16 {
                let idx = 16 * g + i;
                let v = (iscale * src[idx]).round_ties_even() as i32;
                let qb = v.min(127) as i8;
                qo[idx] = qb as u8;
                sum += qb as i32;
            }
            so[g] = sum;
        }
        d[blk] = 1.0 / iscale;
    }
}

/// The Q8_K-quantized values of a row as f32 (`q * d`), for checks.
pub fn q8k_values(q: &[u8], d: f32, out: &mut [f32]) {
    for i in 0..out.len() {
        out[i] = (q[i] as i8 as f32) * d;
    }
}

/// Panel `p` of a row-major `[n][k]` Q4_K matrix (`k / 256` blocks of 144
/// bytes per row), into `out` (`k / 256` super-blocks of `Q4K_PANEL_BYTES`).
/// Rows past `n` are zero.
pub fn pack_panel_q4k(bytes: &[u8], n: usize, k: usize, p: usize, out: &mut [u8]) {
    let nb = k / QK_K;
    let row_bytes = nb * Q4K_BLOCK;
    for b in 0..nb {
        let o = &mut out[b * Q4K_PANEL_BYTES..(b + 1) * Q4K_PANEL_BYTES];
        o.fill(0);
        for l in 0..PANEL {
            let r = p * PANEL + l;
            if r >= n {
                continue;
            }
            let blk = &bytes[r * row_bytes + b * Q4K_BLOCK..r * row_bytes + (b + 1) * Q4K_BLOCK];
            o[4 * l..4 * l + 4].copy_from_slice(&half(blk, 0).to_le_bytes());
            o[64 + 4 * l..64 + 4 * l + 4].copy_from_slice(&half(blk, 2).to_le_bytes());
            for j in 0..8 {
                let (sc, m) = scale_min_k4(j, &blk[4..16]);
                o[128 + j * PANEL + l] = sc;
                o[256 + j * PANEL + l] = m;
            }
            let qs = &blk[16..144];
            let nib = |i: usize| -> u8 {
                // Value i of the block (0..256).
                let c = i / 64;
                let e = i % 64;
                if e < 32 {
                    qs[32 * c + e] & 0xf
                } else {
                    qs[32 * c + e - 32] >> 4
                }
            };
            for j in 0..8 {
                for v in 0..4 {
                    for e in 0..4 {
                        let lo = nib(32 * j + 4 * v + e);
                        let hi = nib(32 * j + 16 + 4 * v + e);
                        o[384 + (j * 4 + v) * 64 + 4 * l + e] = lo | (hi << 4);
                    }
                }
            }
        }
    }
}

/// Panel `p` of a row-major `[n][k]` Q5_K matrix (`k / 256` blocks of 176
/// bytes per row), into `out` (`k / 256` super-blocks of `Q5K_PANEL_BYTES`).
/// Rows past `n` are zero.
pub fn pack_panel_q5k(bytes: &[u8], n: usize, k: usize, p: usize, out: &mut [u8]) {
    let nb = k / QK_K;
    let row_bytes = nb * Q5K_BLOCK;
    for b in 0..nb {
        let o = &mut out[b * Q5K_PANEL_BYTES..(b + 1) * Q5K_PANEL_BYTES];
        o.fill(0);
        for l in 0..PANEL {
            let r = p * PANEL + l;
            if r >= n {
                continue;
            }
            let blk = &bytes[r * row_bytes + b * Q5K_BLOCK..r * row_bytes + (b + 1) * Q5K_BLOCK];
            o[4 * l..4 * l + 4].copy_from_slice(&half(blk, 0).to_le_bytes());
            o[64 + 4 * l..64 + 4 * l + 4].copy_from_slice(&half(blk, 2).to_le_bytes());
            for j in 0..8 {
                let (sc, m) = scale_min_k4(j, &blk[4..16]);
                o[128 + j * PANEL + l] = sc;
                o[256 + j * PANEL + l] = m;
            }
            for j in 0..8 {
                for v in 0..8 {
                    for e in 0..4 {
                        o[384 + (j * 8 + v) * 64 + 4 * l + e] = q5k_raw(blk, 32 * j + 4 * v + e);
                    }
                }
            }
        }
    }
}

/// Panel `p` of a row-major `[n][k]` Q6_K matrix, into `out` (`k / 256`
/// super-blocks of `Q6K_PANEL_BYTES`). Rows past `n` are zero.
pub fn pack_panel_q6k(bytes: &[u8], n: usize, k: usize, p: usize, out: &mut [u8]) {
    let nb = k / QK_K;
    let row_bytes = nb * Q6K_BLOCK;
    for b in 0..nb {
        let o = &mut out[b * Q6K_PANEL_BYTES..(b + 1) * Q6K_PANEL_BYTES];
        o.fill(0);
        for l in 0..PANEL {
            let r = p * PANEL + l;
            if r >= n {
                continue;
            }
            let blk = &bytes[r * row_bytes + b * Q6K_BLOCK..r * row_bytes + (b + 1) * Q6K_BLOCK];
            o[4 * l..4 * l + 4].copy_from_slice(&half(blk, 208).to_le_bytes());
            for j in 0..16 {
                o[64 + j * PANEL + l] = blk[192 + j];
            }
            for j in 0..16 {
                for v in 0..4 {
                    for e in 0..4 {
                        o[320 + (j * 4 + v) * 64 + 4 * l + e] = q6k_raw(blk, 16 * j + 4 * v + e);
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn f32_at(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// The reference Q4_K tile: `y[R][16] +=` the product of `R` Q8_K rows
/// (`xq` `[k / 256][R][256]`, `xd` `[k / 256][R]`, `xs` `[k / 256][R][16]`)
/// with one Q4_K panel. Per super-block, row `r` and column `l`:
/// `isum = sum_j sc[j][l] * dot_j` and `msum = sum_j m[j][l] * (s[2j] +
/// s[2j+1])` in exact integers, then `y = fma(isum, D[l] * xd, y)` and
/// `y = fma(msum, -(M[l] * xd), y)`. Every kernel set computes this (fused
/// where the target has FMA).
pub fn tile_q4k_rows(rows: usize, xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % Q4K_PANEL_BYTES == 0, "tile_q4k: shapes");
    let nb = w.len() / Q4K_PANEL_BYTES;
    assert!(
        xq.len() == nb * rows * QK_K
            && xd.len() == nb * rows
            && xs.len() == nb * rows * 16
            && y.len() == rows * PANEL,
        "tile_q4k: shapes"
    );
    for b in 0..nb {
        let o = &w[b * Q4K_PANEL_BYTES..(b + 1) * Q4K_PANEL_BYTES];
        for r in 0..rows {
            let at = b * rows + r;
            let xr = &xq[at * QK_K..(at + 1) * QK_K];
            let sr = &xs[at * 16..(at + 1) * 16];
            for l in 0..PANEL {
                let mut isum: i32 = 0;
                let mut msum: i32 = 0;
                for j in 0..8 {
                    let mut dot: i32 = 0;
                    for v in 0..4 {
                        for e in 0..4 {
                            let byte = o[384 + (j * 4 + v) * 64 + 4 * l + e];
                            dot += (byte & 0xf) as i32 * (xr[32 * j + 4 * v + e] as i8 as i32);
                            dot += (byte >> 4) as i32 * (xr[32 * j + 16 + 4 * v + e] as i8 as i32);
                        }
                    }
                    isum += dot * o[128 + j * PANEL + l] as i32;
                    msum += (sr[2 * j] + sr[2 * j + 1]) * o[256 + j * PANEL + l] as i32;
                }
                let dl = f32_at(o, 4 * l) * xd[at];
                let ml = -(f32_at(o, 64 + 4 * l) * xd[at]);
                let acc = &mut y[r * PANEL + l];
                *acc = crate::v8::fmadd(isum as f32, dl, *acc);
                *acc = crate::v8::fmadd(msum as f32, ml, *acc);
            }
        }
    }
}

/// The reference Q5_K tile, as `tile_q4k_rows` for a Q5_K panel: per
/// super-block `isum = sum_j sc[j][l] * dot_j` (`dot_j` over the unpacked
/// 5-bit unsigned `q`) and `msum = sum_j m[j][l] * (s[2j] + s[2j+1])` in
/// exact integers, then `y = fma(isum, D[l] * xd, y)` and
/// `y = fma(msum, -(M[l] * xd), y)`.
pub fn tile_q5k_rows(rows: usize, xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % Q5K_PANEL_BYTES == 0, "tile_q5k: shapes");
    let nb = w.len() / Q5K_PANEL_BYTES;
    assert!(
        xq.len() == nb * rows * QK_K
            && xd.len() == nb * rows
            && xs.len() == nb * rows * 16
            && y.len() == rows * PANEL,
        "tile_q5k: shapes"
    );
    for b in 0..nb {
        let o = &w[b * Q5K_PANEL_BYTES..(b + 1) * Q5K_PANEL_BYTES];
        for r in 0..rows {
            let at = b * rows + r;
            let xr = &xq[at * QK_K..(at + 1) * QK_K];
            let sr = &xs[at * 16..(at + 1) * 16];
            for l in 0..PANEL {
                let mut isum: i32 = 0;
                let mut msum: i32 = 0;
                for j in 0..8 {
                    let mut dot: i32 = 0;
                    for v in 0..8 {
                        for e in 0..4 {
                            dot += o[384 + (j * 8 + v) * 64 + 4 * l + e] as i32
                                * (xr[32 * j + 4 * v + e] as i8 as i32);
                        }
                    }
                    isum += dot * o[128 + j * PANEL + l] as i32;
                    msum += (sr[2 * j] + sr[2 * j + 1]) * o[256 + j * PANEL + l] as i32;
                }
                let dl = f32_at(o, 4 * l) * xd[at];
                let ml = -(f32_at(o, 64 + 4 * l) * xd[at]);
                let acc = &mut y[r * PANEL + l];
                *acc = crate::v8::fmadd(isum as f32, dl, *acc);
                *acc = crate::v8::fmadd(msum as f32, ml, *acc);
            }
        }
    }
}

/// The reference Q6_K tile, as `tile_q4k_rows` for a Q6_K panel: per
/// super-block `isum = sum_j sc[j][l] * (dot_j - 32 * s[j])` in exact
/// integers (`dot_j` over the unsigned `q`), then `y = fma(isum, D[l] * xd, y)`.
pub fn tile_q6k_rows(rows: usize, xq: &[u8], xd: &[f32], xs: &[i32], w: &[u8], y: &mut [f32]) {
    assert!(w.len() % Q6K_PANEL_BYTES == 0, "tile_q6k: shapes");
    let nb = w.len() / Q6K_PANEL_BYTES;
    assert!(
        xq.len() == nb * rows * QK_K
            && xd.len() == nb * rows
            && xs.len() == nb * rows * 16
            && y.len() == rows * PANEL,
        "tile_q6k: shapes"
    );
    for b in 0..nb {
        let o = &w[b * Q6K_PANEL_BYTES..(b + 1) * Q6K_PANEL_BYTES];
        for r in 0..rows {
            let at = b * rows + r;
            let xr = &xq[at * QK_K..(at + 1) * QK_K];
            let sr = &xs[at * 16..(at + 1) * 16];
            for l in 0..PANEL {
                let mut isum: i32 = 0;
                for j in 0..16 {
                    let mut dot: i32 = 0;
                    for v in 0..4 {
                        for e in 0..4 {
                            dot += o[320 + (j * 4 + v) * 64 + 4 * l + e] as i32
                                * (xr[16 * j + 4 * v + e] as i8 as i32);
                        }
                    }
                    isum += (dot - 32 * sr[j]) * (o[64 + j * PANEL + l] as i8 as i32);
                }
                let dl = f32_at(o, 4 * l) * xd[at];
                let acc = &mut y[r * PANEL + l];
                *acc = crate::v8::fmadd(isum as f32, dl, *acc);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::f32_to_f16;

    fn rng(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 8
        }
    }

    /// A random Q4_K row of `k` values and a random Q6_K row.
    pub(crate) fn q4k_row(k: usize, seed: u32) -> Vec<u8> {
        let mut next = rng(seed);
        let mut v = Vec::new();
        for _ in 0..k / QK_K {
            v.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
            v.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5).to_le_bytes());
            for _ in 0..140 {
                v.push((next() & 0xff) as u8);
            }
        }
        v
    }

    pub(crate) fn q5k_row(k: usize, seed: u32) -> Vec<u8> {
        let mut next = rng(seed);
        let mut v = Vec::new();
        for _ in 0..k / QK_K {
            v.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
            v.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5).to_le_bytes());
            for _ in 0..172 {
                v.push((next() & 0xff) as u8);
            }
        }
        v
    }

    pub(crate) fn q6k_row(k: usize, seed: u32) -> Vec<u8> {
        let mut next = rng(seed);
        let mut v = Vec::new();
        for _ in 0..k / QK_K {
            for _ in 0..208 {
                v.push((next() & 0xff) as u8);
            }
            v.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
        }
        v
    }

    /// The tile kernels give the f32 product of the Q8_K values with the
    /// dequantized weights, up to f32 rounding of that sum.
    #[test]
    fn tiles_match_dequantized_product() {
        let (n, k, rows) = (20usize, 512usize, 3usize);
        for kind in 0..3 {
            let mut bytes = Vec::new();
            for r in 0..n {
                bytes.extend(match kind {
                    0 => q4k_row(k, r as u32 + 1),
                    1 => q5k_row(k, r as u32 + 1),
                    _ => q6k_row(k, r as u32 + 1),
                });
            }
            let mut wf = vec![0.0f32; n * k];
            let bs = match kind {
                0 => Q4K_BLOCK,
                1 => Q5K_BLOCK,
                _ => Q6K_BLOCK,
            };
            for (i, blk) in bytes.chunks(bs).enumerate() {
                let dst = &mut wf[i * QK_K..(i + 1) * QK_K];
                match kind {
                    0 => dequant_q4k(blk, dst),
                    1 => dequant_q5k(blk, dst),
                    _ => dequant_q6k(blk, dst),
                }
            }
            let mut next = rng(77);
            let x: Vec<f32> = (0..rows * k)
                .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let nb = k / QK_K;
            let (mut q, mut d, mut s) = (
                vec![0u8; nb * rows * QK_K],
                vec![0.0f32; nb * rows],
                vec![0i32; nb * rows * 16],
            );
            quantize_rows_q8k(&x, rows, k, rows, 0, &mut q, &mut d, &mut s);
            let plen = match kind {
                0 => Q4K_PANEL_BYTES,
                1 => Q5K_PANEL_BYTES,
                _ => Q6K_PANEL_BYTES,
            };
            for p in 0..2 {
                let mut panel = vec![0u8; nb * plen];
                match kind {
                    0 => pack_panel_q4k(&bytes, n, k, p, &mut panel),
                    1 => pack_panel_q5k(&bytes, n, k, p, &mut panel),
                    _ => pack_panel_q6k(&bytes, n, k, p, &mut panel),
                }
                let mut y = vec![0.0f32; rows * PANEL];
                match kind {
                    0 => tile_q4k_rows(rows, &q, &d, &s, &panel, &mut y),
                    1 => tile_q5k_rows(rows, &q, &d, &s, &panel, &mut y),
                    _ => tile_q6k_rows(rows, &q, &d, &s, &panel, &mut y),
                }
                for r in 0..rows {
                    for l in 0..PANEL {
                        let col = p * PANEL + l;
                        let mut want = 0.0f64;
                        if col < n {
                            for c in 0..k {
                                let xv = (q[((c / QK_K) * rows + r) * QK_K + c % QK_K] as i8
                                    as f64)
                                    * d[(c / QK_K) * rows + r] as f64;
                                want += xv * wf[col * k + c] as f64;
                            }
                        }
                        let got = y[r * PANEL + l] as f64;
                        assert!(
                            (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                            "kind {} r {} col {}: {} vs {}",
                            kind,
                            r,
                            col,
                            got,
                            want
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn q8k_matches_ggml_rule() {
        let mut x = vec![0.0f32; 256];
        for i in 0..256 {
            x[i] = ((i * 37 % 101) as f32 - 50.0) * 0.01;
        }
        x[7] = -0.9;
        let (mut q, mut d, mut s) = (vec![0u8; 256], vec![0.0f32; 1], vec![0i32; 16]);
        quantize_rows_q8k(&x, 1, 256, 1, 0, &mut q, &mut d, &mut s);
        // max is -0.9, so iscale is positive and x[7] maps to -127.
        assert_eq!(q[7] as i8, -127);
        assert!((d[0] - 0.9 / 127.0).abs() < 1e-9);
        let sum: i32 = q[..16].iter().map(|&v| v as i8 as i32).sum();
        assert_eq!(s[0], sum);
    }
}
