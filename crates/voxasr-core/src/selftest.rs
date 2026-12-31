//! Op-level cross-check. Every case runs on two backends with the same
//! pseudo-random inputs and the largest difference is reported relative to
//! the reference's magnitude. The portable CPU kernel set is the reference.
//!
//! Two phases, because a backend's weights are fixed once a session exists:
//! [`build_weights`] puts every test weight into a [`WeightSink`], then
//! [`run`] runs every case on a session and returns the outputs.
//!
//! Edge shapes: one row, rows that are not a multiple of any tile, a row
//! count past a routing threshold, odd output widths, binary16 subnormals and
//! zeros in the weights, and a NaN in one input row (it must stay in that
//! row's outputs and nowhere else).

use crate::kernels::{f32_to_f16, f16_to_f32};
use crate::ops::{s2_len, Act, Buf, DType, EngineError, Ops, Weight, WeightSink};

/// Deterministic xorshift values in [-scale, scale).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }
    pub fn next(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
    }
    pub fn fill(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

pub fn to_f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
    }
    out
}

/// ggml Q8_0 blocks for `v` (rows of `cols`, a multiple of 32).
pub fn to_q8_0_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() / 32 * 34);
    for blk in v.chunks(32) {
        let amax = blk.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &x in blk {
            out.push(((x * id).round() as i32).clamp(-127, 127) as i8 as u8);
        }
    }
    out
}

/// Random ggml K-quant rows (`rows x cols`, `cols` a multiple of 256):
/// any bytes are a valid block, so the scales and quants are random bytes
/// and the f16 super-block scales small. Returns the bytes and the values
/// dequantized as `gguf::to_f32` does.
pub fn random_kquant(rng: &mut Rng, rows: usize, cols: usize, dtype: DType) -> (Vec<u8>, Vec<f32>) {
    use crate::kquant::{dequant_q4k, dequant_q5k, dequant_q6k, Q4K_BLOCK, Q5K_BLOCK, Q6K_BLOCK, QK_K};
    let nb = rows * cols / QK_K;
    let bs = match dtype {
        DType::Q4K => Q4K_BLOCK,
        DType::Q5K => Q5K_BLOCK,
        DType::Q6K => Q6K_BLOCK,
        _ => panic!("random_kquant: not a K-quant"),
    };
    let mut bytes = Vec::with_capacity(nb * bs);
    let byte = |rng: &mut Rng| ((rng.next() + 1.0) * 127.99) as u8;
    for _ in 0..nb {
        match dtype {
            DType::Q6K => {
                for _ in 0..208 {
                    bytes.push(byte(rng));
                }
                bytes.extend_from_slice(&f32_to_f16(2e-4 + 1e-4 * rng.next()).to_le_bytes());
            }
            DType::Q5K => {
                bytes.extend_from_slice(&f32_to_f16(5e-4 + 2e-4 * rng.next()).to_le_bytes());
                bytes.extend_from_slice(&f32_to_f16(2e-3 + 1e-3 * rng.next()).to_le_bytes());
                for _ in 0..172 {
                    bytes.push(byte(rng));
                }
            }
            _ => {
                bytes.extend_from_slice(&f32_to_f16(1e-3 + 5e-4 * rng.next()).to_le_bytes());
                bytes.extend_from_slice(&f32_to_f16(2e-3 + 1e-3 * rng.next()).to_le_bytes());
                for _ in 0..140 {
                    bytes.push(byte(rng));
                }
            }
        }
    }
    let mut deq = vec![0.0f32; rows * cols];
    for (i, blk) in bytes.chunks(bs).enumerate() {
        let dst = &mut deq[i * QK_K..(i + 1) * QK_K];
        match dtype {
            DType::Q4K => dequant_q4k(blk, dst),
            DType::Q5K => dequant_q5k(blk, dst),
            _ => dequant_q6k(blk, dst),
        }
    }
    (bytes, deq)
}

/// K-quant product shapes: Q4_K and Q5_K with an output width off every tile
/// (1000) over several super-blocks, and Q6_K (a tied head's type).
pub const Q4K_SHAPE: (usize, usize) = (1000, 1280);
pub const Q5K_SHAPE: (usize, usize) = (1000, 768);
pub const Q6K_SHAPE: (usize, usize) = (520, 512);
/// Row counts for K-quant products: one row, tile edges, the large-M path.
pub const QK_ROWS: [usize; 8] = [1, 2, 5, 7, 13, 37, 64, 130];

/// The test weights, in a fixed order (the same in every sink).
pub struct TestWeights {
    w: Vec<Weight>,
}

const MAT_K: usize = 1024;
const MAT_N: usize = 2048;
const D: usize = 1024;

/// Row counts for the binary16 products: one row, tile and block edges, the
/// fused-path threshold (64) and past it.
pub const F16_ROWS: [usize; 13] = [1, 2, 6, 13, 16, 17, 37, 60, 64, 65, 119, 130, 455];
pub const Q8_ROWS: [usize; 6] = [1, 5, 13, 37, 64, 130];
pub const ATT_LENS: [usize; 7] = [1, 2, 23, 60, 61, 130, 455];
/// (length, window) pairs where the window cuts in.
pub const ATT_WINDOWED: [(usize, usize); 3] = [(130, 1), (455, 64), (700, 256)];

/// Plain attention cases (t, heads, head width, future): Sortformer's
/// transformer (8 x 24) at one row, odd lengths and its largest default
/// length (378), with and without a mask, and wider heads.
pub const PLAIN_ATT: [(usize, usize, usize, Option<usize>); 7] =
    [(1, 8, 24, None), (2, 8, 24, None), (37, 8, 24, None), (190, 8, 24, None), (378, 8, 24, None), (378, 8, 24, Some(7)), (61, 2, 64, Some(0))];

/// Weights with some binary16 zeros and subnormals mixed in.
fn weight_values(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    let mut v = rng.fill(n, scale);
    for i in (0..n).step_by(97) {
        v[i] = 0.0;
    }
    for i in (5..n).step_by(131) {
        // A subnormal half: k * 2^-24 for small k.
        v[i] = f16_to_f32(((i % 1023) + 1) as u16) * if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    v
}

pub fn build_weights(s: &mut dyn WeightSink, with_q8: bool) -> Result<TestWeights, EngineError> {
    let mut rng = Rng::new(12345);
    let mut w = Vec::new();
    // 0, 1: binary16 matrix and bias.
    let wv = weight_values(&mut rng, MAT_N * MAT_K, 0.05);
    w.push(s.weight_f16(&[&to_f16_bytes(&wv)], MAT_N, MAT_K)?);
    w.push(s.weight_f32(&rng.fill(MAT_N, 0.1), 1, MAT_N)?);
    // 2: f32 matrix 256x256.
    w.push(s.weight_f32(&rng.fill(256 * 256, 0.1), 256, 256)?);
    // 3: odd width binary16 (n = 1000, k = 40) and 4: its bias.
    let wo = weight_values(&mut rng, 1000 * 40, 0.2);
    w.push(s.weight_f16(&[&to_f16_bytes(&wo)], 1000, 40)?);
    w.push(s.weight_f32(&rng.fill(1000, 0.1), 1, 1000)?);
    // 5, 6: layer norm gamma, beta.
    w.push(s.weight_f32(&rng.fill(D, 1.0), 1, D)?);
    w.push(s.weight_f32(&rng.fill(D, 0.5), 1, D)?);
    // 7, 8, 9: depthwise conv kernel, scale, shift.
    w.push(s.weight_f32(&rng.fill(D * 9, 0.3), D, 9)?);
    w.push(s.weight_f32(&rng.fill(D, 1.0), 1, D)?);
    w.push(s.weight_f32(&rng.fill(D, 0.2), 1, D)?);
    // 10, 11: attention biases u, v.
    w.push(s.weight_f32(&rng.fill(D, 0.1), 8, 128)?);
    w.push(s.weight_f32(&rng.fill(D, 0.1), 8, 128)?);
    // 12, 13: subsampling conv kernel and bias.
    w.push(s.weight_f32(&rng.fill(256 * 9, 0.3), 256, 9)?);
    w.push(s.weight_f32(&rng.fill(256, 0.1), 1, 256)?);
    // 14: Q8_0 matrix 1024 x 1024 (only if the sink takes Q8_0), and 15:
    // the same values dequantized, as f32.
    let q = rng.fill(1024 * 1024, 0.05);
    let qb = to_q8_0_bytes(&q);
    let mut deq = Vec::with_capacity(q.len());
    for blk in qb.chunks(34) {
        let d = f16_to_f32((blk[0] as u16) | ((blk[1] as u16) << 8));
        for &v in &blk[2..] {
            deq.push(d * (v as i8 as f32));
        }
    }
    if with_q8 {
        w.push(s.weight_q8_0(&[&qb], 1024, 1024)?);
        w.push(s.weight_f32(&deq, 1024, 1024)?);
        // 16, 17: Q4_K and its dequantized values; 18, 19: Q5_K; 20, 21: Q6_K.
        for (dt, (n, k)) in [(DType::Q4K, Q4K_SHAPE), (DType::Q5K, Q5K_SHAPE), (DType::Q6K, Q6K_SHAPE)] {
            let (bytes, deq) = random_kquant(&mut rng, n, k, dt);
            w.push(s.weight_kquant(&[&bytes], n, k, dt)?);
            w.push(s.weight_f32(&deq, n, k)?);
        }
        // 22, 23, 24: Q4_K 1000 x 1024, Q5_K 1000 x 1024, and Q6_K 520 x 2048
        // (one-row GPU kernels take K in whole 1024s).
        for (dt, n, k) in [(DType::Q4K, 1000usize, 1024usize), (DType::Q5K, 1000, 1024), (DType::Q6K, 520, 2048)] {
            let (bytes, _) = random_kquant(&mut rng, n, k, dt);
            w.push(s.weight_kquant(&[&bytes], n, k, dt)?);
        }
    }
    // Attention biases u, v for 8 heads of 160 (Cohere's encoder), after
    // the optional weights so their indices depend on `with_q8`.
    w.push(s.weight_f32(&rng.fill(1280, 0.1), 8, 160)?);
    w.push(s.weight_f32(&rng.fill(1280, 0.1), 8, 160)?);
    Ok(TestWeights { w })
}

fn case(ops: &mut dyn Ops, input: &[f32], out_len: usize, op: &mut dyn FnMut(&mut dyn Ops, Buf, Buf)) -> Result<Vec<f32>, EngineError> {
    let a = ops.arena_create();
    let r = (|| {
        let i = ops.buffer(a, input.len().max(1))?;
        let o = ops.buffer(a, out_len)?;
        ops.write(i, input)?;
        op(ops, i, o);
        ops.flush()?;
        let mut r = vec![0.0f32; out_len];
        ops.read(o, &mut r)?;
        Ok(r)
    })();
    ops.arena_free(a);
    r
}

/// Every case's name, output and tolerance against the reference.
pub fn run(ops: &mut dyn Ops, tw: &TestWeights) -> Result<Vec<(String, Vec<f32>, f32)>, EngineError> {
    let w = &tw.w;
    let mut rng = Rng::new(777);
    let mut out = Vec::new();
    for &m in F16_ROWS.iter() {
        let mut x = rng.fill(m * MAT_K, 1.0);
        if m == 37 {
            // A NaN in row 5: that row's outputs are NaN, the others are not.
            x[5 * MAT_K + 17] = f32::NAN;
        }
        let r = case(ops, &x, m * MAT_N, &mut |o, i, r| o.matmul(i, &w[0], Some(&w[1]), r, m, Act::Silu, 0.0))?;
        out.push((format!("matmul f16 silu m={}", m), r, 1e-3));
    }
    for &m in [1usize, 7, 64, 91].iter() {
        let x = rng.fill(m * 256, 1.0);
        let r = case(ops, &x, m * 256, &mut |o, i, r| o.matmul(i, &w[2], None, r, m, Act::Relu, 0.5))?;
        out.push((format!("matmul f32 relu acc m={}", m), r, 1e-3));
    }
    for &m in [3usize, 33].iter() {
        let x = rng.fill(m * 40, 1.0);
        let r = case(ops, &x, m * 1000, &mut |o, i, r| o.matmul(i, &w[3], Some(&w[4]), r, m, Act::None, 0.0))?;
        out.push((format!("matmul f16 n=1000 k=40 m={}", m), r, 1e-3));
    }
    for &m in Q8_ROWS.iter() {
        // Drawn either way, so later cases see the same inputs on every backend.
        let x = rng.fill(m * 1024, 1.0);
        if w.len() > 15 {
            let r = case(ops, &x, m * 1024, &mut |o, i, r| o.matmul(i, &w[15], None, r, m, Act::None, 0.0))?;
            out.push((format!("matmul q8_0 dequantized m={}", m), r, 1e-3));
            let r = case(ops, &x, m * 1024, &mut |o, i, r| o.matmul(i, &w[14], None, r, m, Act::None, 0.0))?;
            // Backends that keep activations in f32 differ from the
            // reference's 8-bit activations by the quantization error.
            out.push((format!("matmul q8_0 m={}", m), r, 3e-2));
        }
    }
    for (wi, (n, k), tag, has_bias) in [(16usize, Q4K_SHAPE, "q4_k", true), (18, Q5K_SHAPE, "q5_k", true), (20, Q6K_SHAPE, "q6_k", false)] {
        for &m in QK_ROWS.iter() {
            // Drawn either way, so later cases see the same inputs on every backend.
            let mut x = rng.fill(m * k, 1.0);
            if w.len() > 21 {
                if m == 13 {
                    // A zero row (Q8_K's amax == 0 case) and a large outlier.
                    for v in &mut x[3 * k..4 * k] {
                        *v = 0.0;
                    }
                    x[5 * k + 300] = 40.0;
                }
                let r = case(ops, &x, m * n, &mut |o, i, r| o.matmul(i, &w[wi], has_bias.then_some(&w[4]), r, m, Act::None, 0.0))?;
                out.push((format!("matmul {} m={}", tag, m), r, 3e-3));
                let r = case(ops, &x, m * n, &mut |o, i, r| o.matmul(i, &w[wi + 1], has_bias.then_some(&w[4]), r, m, Act::None, 0.0))?;
                out.push((format!("matmul {} dequantized m={}", tag, m), r, 1e-3));
            }
        }
    }
    for (wi, n, k, tag, has_bias) in [(22usize, 1000usize, 1024usize, "q4_k", true), (23, 1000, 1024, "q5_k", true), (24, 520, 2048, "q6_k", false)] {
        for &m in [1usize, 2].iter() {
            let mut x = rng.fill(m * k, 1.0);
            x[k / 3] = 25.0;
            if w.len() > 26 {
                let b = has_bias.then_some(&w[4]);
                let r = case(ops, &x, m * n, &mut |o, i, r| o.matmul(i, &w[wi], b, r, m, Act::Relu, 0.0))?;
                out.push((format!("matmul {} k={} relu m={}", tag, k, m), r, 3e-3));
            }
        }
    }
    let xl = rng.fill(29 * D, 3.0);
    out.push((String::from("layer_norm"), case(ops, &xl, 29 * D, &mut |o, i, r| o.layer_norm(i, r, 29, D, &w[5], &w[6], 1e-5))?, 1e-3));
    let xg = rng.fill(29 * 2 * D, 2.0);
    out.push((String::from("glu"), case(ops, &xg, 29 * D, &mut |o, i, r| o.glu(i, r, 29, D))?, 1e-3));
    for &t in [1usize, 29].iter() {
        let xd = rng.fill(t * D, 1.0);
        out.push((format!("dwconv1d_bn_silu t={}", t), case(ops, &xd, t * D, &mut |o, i, r| o.dwconv1d_bn_silu(i, r, t, D, &w[7], &w[8], &w[9]))?, 1e-3));
    }
    let cases: Vec<(usize, usize)> = ATT_LENS.iter().map(|&t| (t, 0)).chain(ATT_WINDOWED.iter().copied()).collect();
    for (t, window) in cases {
        let qkv = rng.fill(t * 3 * D, 1.0);
        let pos = rng.fill((2 * t - 1) * D, 1.0);
        let a = ops.arena_create();
        let r = (|| {
            let q = ops.buffer(a, t * 3 * D)?;
            let p = ops.buffer(a, (2 * t - 1) * D)?;
            let o = ops.buffer(a, t * D)?;
            ops.write(q, &qkv)?;
            ops.write(p, &pos)?;
            ops.rel_attention(q, p, &w[10], &w[11], o, t, 8, 128, window);
            ops.flush()?;
            let mut r = vec![0.0f32; t * D];
            ops.read(o, &mut r)?;
            Ok(r)
        })();
        ops.arena_free(a);
        let name = if window > 0 { format!("rel_attention t={} window={}", t, window) } else { format!("rel_attention t={}", t) };
        out.push((name, r?, 1e-3));
    }
    let c = 256;
    for &(ti, fi) in [(41usize, 128usize), (1, 128)].iter() {
        let xc = rng.fill(ti * fi, 1.0);
        let olen = s2_len(ti) * s2_len(fi) * c;
        out.push((format!("conv2d_s2_relu t={}", ti), case(ops, &xc, olen, &mut |o, i, r| o.conv2d_s2_relu(i, r, ti, fi, &w[12], &w[13]))?, 1e-3));
    }
    let (ti2, fi2) = (21, 64);
    let xc2 = rng.fill(ti2 * fi2 * c, 1.0);
    let olen2 = s2_len(ti2) * s2_len(fi2) * c;
    out.push((String::from("dwconv2d_s2"), case(ops, &xc2, olen2, &mut |o, i, r| o.dwconv2d_s2(i, r, ti2, fi2, c, &w[12], &w[13]))?, 1e-3));
    // Sortformer's ops: the sigmoid epilogue, plain attention, activate.
    for &m in [1usize, 13, 70].iter() {
        let x = rng.fill(m * MAT_K, 1.0);
        let r = case(ops, &x, m * MAT_N, &mut |o, i, r| o.matmul(i, &w[0], Some(&w[1]), r, m, Act::Sigmoid, 0.0))?;
        out.push((format!("matmul f16 sigmoid m={}", m), r, 1e-3));
    }
    for &m in [4usize, 37].iter() {
        let x = rng.fill(m * 1024, 1.0);
        if w.len() > 15 {
            let r = case(ops, &x, m * 1024, &mut |o, i, r| o.matmul(i, &w[15], None, r, m, Act::Sigmoid, 0.0))?;
            out.push((format!("matmul q8_0 dequantized sigmoid m={}", m), r, 1e-3));
        }
    }
    for &(t, heads, dk, future) in PLAIN_ATT.iter() {
        let d = heads * dk;
        let qkv = rng.fill(t * 3 * d, 1.5);
        let r = case(ops, &qkv, t * d, &mut |o, i, r| o.attention(i, r, t, heads, dk, future))?;
        let name = match future {
            Some(f) => format!("attention t={} heads={} dk={} future={}", t, heads, dk, f),
            None => format!("attention t={} heads={} dk={}", t, heads, dk),
        };
        out.push((name, r, 1e-3));
    }
    // Sortformer's encoder: 8 heads of 64, up to 378 frames, full context.
    for &(t, window) in [(61usize, 0usize), (190, 0), (378, 0), (455, 64)].iter() {
        let d = 512;
        let qkv = rng.fill(t * 3 * d, 1.0);
        let pos = rng.fill((2 * t - 1) * d, 1.0);
        let a = ops.arena_create();
        let r = (|| {
            let q = ops.buffer(a, t * 3 * d)?;
            let p = ops.buffer(a, (2 * t - 1) * d)?;
            let o = ops.buffer(a, t * d)?;
            ops.write(q, &qkv)?;
            ops.write(p, &pos)?;
            ops.rel_attention(q, p, &w[10], &w[11], o, t, 8, 64, window);
            ops.flush()?;
            let mut r = vec![0.0f32; t * d];
            ops.read(o, &mut r)?;
            Ok(r)
        })();
        ops.arena_free(a);
        out.push((format!("rel_attention dk=64 t={} window={}", t, window), r?, 1e-3));
    }
    // Cohere's encoder: 8 heads of 160.
    let (u160, v160) = (&w[w.len() - 2], &w[w.len() - 1]);
    for &(t, window) in [(61usize, 0usize), (130, 0), (376, 0), (455, 64)].iter() {
        let d = 1280;
        let qkv = rng.fill(t * 3 * d, 1.0);
        let pos = rng.fill((2 * t - 1) * d, 1.0);
        let a = ops.arena_create();
        let r = (|| {
            let q = ops.buffer(a, t * 3 * d)?;
            let p = ops.buffer(a, (2 * t - 1) * d)?;
            let o = ops.buffer(a, t * d)?;
            ops.write(q, &qkv)?;
            ops.write(p, &pos)?;
            ops.rel_attention(q, p, u160, v160, o, t, 8, 160, window);
            ops.flush()?;
            let mut r = vec![0.0f32; t * d];
            ops.read(o, &mut r)?;
            Ok(r)
        })();
        ops.arena_free(a);
        out.push((format!("rel_attention dk=160 t={} window={}", t, window), r?, 1e-3));
    }
    // The decoder's attention: queries over a key/value buffer [n][2d] (k
    // then v), causal from a position or over every key; one row and a
    // prompt's worth, one key split and several.
    for &(rows, n_kv, causal) in [(1usize, 1usize, Some(0usize)), (9, 9, Some(0)), (1, 40, Some(39)), (1, 376, None), (9, 376, None), (3, 700, None), (2, 1100, Some(1098))].iter() {
        let (heads, dk) = (8, 128);
        let d = heads * dk;
        let qv = rng.fill(rows * d, 1.5);
        let kv = rng.fill(n_kv * 2 * d, 1.5);
        let a = ops.arena_create();
        let r = (|| {
            let q = ops.buffer(a, rows * d)?;
            let c = ops.buffer(a, n_kv * 2 * d)?;
            let o = ops.buffer(a, rows * d)?;
            ops.write(q, &qv)?;
            ops.write(c, &kv)?;
            ops.mha(q, d, c, c.view(d), 2 * d, o, rows, n_kv, heads, dk, causal);
            ops.flush()?;
            let mut r = vec![0.0f32; rows * d];
            ops.read(o, &mut r)?;
            Ok(r)
        })();
        ops.arena_free(a);
        let name = match causal {
            Some(p0) => format!("mha rows={} keys={} causal from {}", rows, n_kv, p0),
            None => format!("mha rows={} keys={}", rows, n_kv),
        };
        out.push((name, r?, 1e-3));
    }
    // Whisper's ops: GELU (in products and alone), add, im2col, copy, and
    // long full-context attention of head width 64.
    for &m in [1usize, 37].iter() {
        let x = rng.fill(m * MAT_K, 1.0);
        let r = case(ops, &x, m * MAT_N, &mut |o, i, r| o.matmul(i, &w[0], Some(&w[1]), r, m, Act::Gelu, 0.0))?;
        out.push((format!("matmul f16 gelu m={}", m), r, 1e-3));
    }
    {
        let x = rng.fill(2 * 5000, 2.0);
        let r = case(ops, &x, 5000, &mut |o, i, r| {
            o.matmul(i, &w[2], None, r, 1, Act::None, 0.0);
            o.add(i.view(5000), r, 5000);
        })?;
        out.push((String::from("add n=5000"), r, 1e-3));
        let r = case(ops, &x, 5000, &mut |o, i, r| {
            let _ = o.copy(i.view(1234), r, 5000);
        })?;
        out.push((String::from("copy n=5000"), r, 0.0));
    }
    for &(t, stride) in [(301usize, 1usize), (300, 2), (7, 2)].iter() {
        let c = 96;
        let x = rng.fill(t * c, 1.0);
        let t_out = (t - 1) / stride + 1;
        let r = case(ops, &x, t_out * 3 * c, &mut |o, i, r| o.im2col_k3(i, r, t, c, stride))?;
        out.push((format!("im2col_k3 t={} c={} stride={}", t, c, stride), r, 0.0));
    }
    {
        let (t, heads, dk) = (1500usize, 2usize, 64usize);
        let qkv = rng.fill(t * 3 * heads * dk, 1.5);
        let r = case(ops, &qkv, t * heads * dk, &mut |o, i, r| o.attention(i, r, t, heads, dk, None))?;
        out.push((format!("attention t={} heads={} dk={}", t, heads, dk), r, 1e-3));
    }
    for (act, name) in [(Act::Relu, "relu"), (Act::Sigmoid, "sigmoid"), (Act::Silu, "silu"), (Act::Gelu, "gelu")] {
        let mut x = rng.fill(4099, 8.0);
        x[7] = 90.0;
        x[8] = -90.0;
        out.push((format!("activate {} n=4099", name), case(ops, &x, 4099, &mut |o, i, r| o.activate(i, r, 4099, act))?, 1e-3));
    }
    run_variants(ops, w, &mut rng, &mut out)?;
    Ok(out)
}

/// Two inputs, one output: `op(ops, a, b, out)`.
fn case2(ops: &mut dyn Ops, a_in: &[f32], b_in: &[f32], out_len: usize, op: &mut dyn FnMut(&mut dyn Ops, Buf, Buf, Buf)) -> Result<Vec<f32>, EngineError> {
    let a = ops.arena_create();
    let r = (|| {
        let x = ops.buffer(a, a_in.len().max(1))?;
        let y = ops.buffer(a, b_in.len().max(1))?;
        let o = ops.buffer(a, out_len)?;
        ops.write(x, a_in)?;
        ops.write(y, b_in)?;
        op(ops, x, y, o);
        ops.flush()?;
        let mut r = vec![0.0f32; out_len];
        ops.read(o, &mut r)?;
        Ok(r)
    })();
    ops.arena_free(a);
    r
}

/// The conformer variants' ops (GigaAM, cache-aware streaming models).
fn run_variants(ops: &mut dyn Ops, w: &[Weight], rng: &mut Rng, out: &mut Vec<(String, Vec<f32>, f32)>) -> Result<(), EngineError> {
    use crate::ops::{causal_s2_len, conv_len};
    let c = 256;
    for &(ti, fi) in [(41usize, 128usize), (1, 128), (20, 80)].iter() {
        let xc = rng.fill(ti * fi, 1.0);
        let olen = causal_s2_len(ti) * causal_s2_len(fi) * c;
        out.push((format!("conv2d_s2_relu_causal t={} f={}", ti, fi), case(ops, &xc, olen, &mut |o, i, r| o.conv2d_s2_relu_causal(i, r, ti, fi, &w[12], &w[13]))?, 1e-3));
    }
    for &(ti, fi) in [(21usize, 64usize), (22, 65)].iter() {
        let xc = rng.fill(ti * fi * c, 1.0);
        let olen = causal_s2_len(ti) * causal_s2_len(fi) * c;
        out.push((format!("dwconv2d_s2_causal t={} f={}", ti, fi), case(ops, &xc, olen, &mut |o, i, r| o.dwconv2d_s2_causal(i, r, ti, fi, c, &w[12], &w[13]))?, 1e-3));
    }
    for &(t, left, bias) in [(1usize, 4usize, true), (29, 4, true), (29, 8, false), (30, 0, true)].iter() {
        let xd = rng.fill(t * D, 1.0);
        let b = if bias { Some(&w[9]) } else { None };
        out.push((format!("dwconv1d t={} left={} bias={}", t, left, bias), case(ops, &xd, t * D, &mut |o, i, r| o.dwconv1d(i, r, t, D, &w[7], b, left))?, 1e-3));
    }
    for &(t, chunk, left) in [(1usize, 14usize, 4usize), (61, 14, 4), (130, 14, 4), (455, 14, 4), (700, 14, 2)].iter() {
        let qkv = rng.fill(t * 3 * D, 1.0);
        let pos = rng.fill((2 * t - 1) * D, 1.0);
        let r = case2(ops, &qkv, &pos, t * D, &mut |o, q, p, r| o.rel_attention_chunked(q, p, &w[10], &w[11], r, t, 8, 128, chunk, left))?;
        out.push((format!("rel_attention_chunked t={} chunk={} left={}", t, chunk, left), r, 1e-3));
    }
    for &(t_in, ch, k, round) in [(41usize, 64usize, 5usize, false), (41, 64, 5, true), (20, 768, 5, true), (1, 64, 5, false)].iter() {
        let x = rng.fill(t_in * ch, 2.0);
        let olen = conv_len(t_in, k, 2, (k - 1) / 2) * k * ch;
        out.push((format!("unfold1d t={} c={} f16={}", t_in, ch, round), case(ops, &x, olen, &mut |o, i, r| o.unfold1d(i, r, t_in, ch, k, 2, (k - 1) / 2, round))?, 1e-6));
    }
    for &(rows, heads, dk) in [(1usize, 16usize, 48usize), (37, 16, 48), (130, 8, 128)].iter() {
        let x = rng.fill(rows * heads * dk, 1.0);
        let table = rng.fill(rows * dk, 1.0);
        out.push((format!("rope rows={} heads={} dk={}", rows, heads, dk), case2(ops, &x, &table, rows * heads * dk, &mut |o, a, b, r| o.rope(a, r, rows, heads, dk, b))?, 1e-6));
    }
    let x = rng.fill(37 * 120, 1.0);
    out.push((String::from("copy_cols"), case(ops, &x, 37 * 300, &mut |o, i, r| o.copy_cols(i, r, 37, 100, 120, 300, 150))?, 0.0));
    // A strided view whose last row is short (SenseVoice's v columns).
    let x = rng.fill(29 * 96, 1.0);
    out.push((String::from("copy_cols view"), case(ops, &x, 29 * 32, &mut |o, i, r| o.copy_cols(i.view(64), r, 29, 32, 96, 32, 0))?, 0.0));
    let (a, b) = (rng.fill(4099, 1.0), rng.fill(4099, 1.0));
    out.push((String::from("add_to n=4099"), case2(ops, &a, &b, 4099, &mut |o, x, y, r| {
        o.copy_cols(y, r, 1, 4099, 4099, 4099, 0);
        o.add_to(x, r, 4099);
    })?, 0.0));
    for &(rows, cols) in [(1usize, 25055usize), (37, 1000), (5, 7)].iter() {
        let mut x = rng.fill(rows * cols, 1.0);
        // A tie: the first of two equal maxima wins.
        x[cols / 3] = 9.0;
        x[cols / 2] = 9.0;
        out.push((format!("argmax_rows rows={} cols={}", rows, cols), case(ops, &x, 2 * rows, &mut |o, i, r| o.argmax_rows(i, r, rows, cols))?, 0.0));
    }
    let x = rng.fill(29 * D, 1.0);
    out.push((String::from("rms_norm"), case(ops, &x, 29 * D, &mut |o, i, r| o.rms_norm(i, r, 29, D, &w[5], 1e-6))?, 1e-5));
    for &(rows, heads, dk) in [(1usize, 12usize, 32usize), (37, 16, 32), (65, 24, 32)].iter() {
        let x = rng.fill(rows * heads * dk, 1.0);
        let table = rng.fill(rows * dk, 1.0);
        out.push((
            format!("rope_interleaved rows={} heads={} dk={}", rows, heads, dk),
            case2(ops, &x, &table, rows * heads * dk, &mut |o, a, b, r| o.rope_interleaved(a, r, rows, heads, dk, b))?,
            1e-6,
        ));
    }
    let (a, b) = (rng.fill(4099, 1.0), rng.fill(4099, 1.0));
    out.push((String::from("scale_add n=4099"), case2(ops, &a, &b, 4099, &mut |o, x, y, r| o.scale_add(x, y, r, 4099, 0.75, 0.25))?, 1e-6));
    let x = rng.fill(29 * 1152, 1.0);
    out.push((
        String::from("gated_mul strided"),
        case(ops, &x, 29 * 384, &mut |o, i, r| o.gated_mul(i, i, r, 29, 384, 1152, 1152, 384))?,
        1e-6,
    ));
    let (a, b) = (rng.fill(29 * D, 1.0), rng.fill(29 * D, 1.0));
    out.push((
        String::from("temporal_mean_add"),
        case2(ops, &a, &b, 29 * D, &mut |o, x, y, r| {
            o.copy_cols(y, r, 29, D, D, D, 0);
            o.temporal_mean_add(x, r, 29, D, &w[5]);
        })?,
        1e-5,
    ));
    for &(t_in, f_in, c, stride, pt, pb, pl, pr) in [(25usize, 64usize, 1usize, 1usize, 2usize, 0usize, 1usize, 1usize), (25, 64, 16, 2, 1, 1, 0, 0)].iter() {
        let x = rng.fill(t_in * f_in * c, 1.0);
        let t_out = (t_in + pt + pb - 3) / stride + 1;
        let f_out = (f_in + pl + pr - 3) / stride + 1;
        let row_w = (9 * c).div_ceil(8) * 8;
        out.push((
            format!("unfold2d t={} f={} c={} s={}", t_in, f_in, c, stride),
            case(ops, &x, t_out * f_out * row_w, &mut |o, i, r| o.unfold2d(i, r, t_in, f_in, c, stride, pt, pb, pl, pr))?,
            0.0,
        ));
    }
    let x = rng.fill(17 * 15 * 256, 1.0);
    out.push((
        String::from("dwconv2d_k3 causal"),
        case(ops, &x, 17 * 15 * 256, &mut |o, i, r| o.dwconv2d_k3(i, r, 17, 15, 256, 2, 1, &w[12], &w[13]))?,
        1e-5,
    ));
    let x = rng.fill(17 * 15 * 64, 1.0);
    out.push((String::from("transpose_last2"), case(ops, &x, 17 * 15 * 64, &mut |o, i, r| o.transpose_last2(i, r, 17, 15, 64))?, 0.0));
    for &(rows, cols) in [(37usize, D), (64, 96), (64, 128)].iter() {
        let x = rng.fill(rows * cols, 2.0);
        out.push((format!("rms_norm rows={} cols={}", rows, cols), case(ops, &x, rows * cols, &mut |o, i, r| o.rms_norm(i, r, rows, cols, &w[5], 2.441_406_2e-10))?, 1e-5));
    }
    {
        let x = rng.fill(37 * 2 * D, 2.0);
        out.push((String::from("swiglu"), case(ops, &x, 37 * D, &mut |o, i, r| o.swiglu(i, r, 37, D))?, 1e-5));
    }
    for &t in [41usize, 1].iter() {
        let x = rng.fill(t * 128, 1.0);
        let n_out = s2_len(t) * s2_len(128) * 256;
        out.push((format!("conv2d_s2_silu t={}", t), case(ops, &x, n_out, &mut |o, i, r| o.conv2d_s2_silu(i, r, t, 128, &w[12], &w[13]))?, 1e-5));
    }
    for &(rows, n_kv, heads, kv_heads, dk, causal) in [
        (6usize, 6usize, 8usize, 4usize, 128usize, Some(0usize)),
        (1, 40, 8, 4, 128, Some(39)),
        (1, 376, 8, 4, 128, None),
        (37, 37, 8, 8, 96, None),
        (37, 37, 8, 8, 160, None),
    ]
    .iter()
    {
        let d = heads * dk;
        let d_kv = kv_heads * dk;
        let qv = rng.fill(rows * d, 1.5);
        let kv = rng.fill(n_kv * 2 * d_kv, 1.5);
        let a = ops.arena_create();
        let r = (|| {
            let q = ops.buffer(a, rows * d)?;
            let c = ops.buffer(a, n_kv * 2 * d_kv)?;
            let o = ops.buffer(a, rows * d)?;
            ops.write(q, &qv)?;
            ops.write(c, &kv)?;
            ops.gqa(q, d, c, c.view(d_kv), 2 * d_kv, o, rows, n_kv, heads, kv_heads, dk, causal);
            ops.flush()?;
            let mut r = vec![0.0f32; rows * d];
            ops.read(o, &mut r)?;
            Ok(r)
        })();
        ops.arena_free(a);
        out.push((format!("gqa rows={} keys={} h={}/{} dk={} causal={:?}", rows, n_kv, heads, kv_heads, dk, causal), r?, 1e-3));
    }
    for &(t, heads, dk, left, right) in [
        (1usize, 8usize, 64usize, 16usize, 4usize),
        (52, 8, 64, 16, 4),
        (52, 8, 64, 16, 0),
        (300, 8, 64, 280, 4),
        (45, 4, 40, 16, 4),
    ]
    .iter()
    {
        let d = heads * dk;
        let qkv = rng.fill(t * 3 * d, 1.5);
        let r = case(ops, &qkv, t * d, &mut |o, i, r| o.attention_window(i, r, t, heads, dk, left, right))?;
        out.push((format!("attention_window t={} h={} dk={} l={} r={}", t, heads, dk, left, right), r, 1e-3));
    }
    Ok(())
}

/// Largest |x - y| over the largest finite |x|. A position where both are
/// NaN agrees; one NaN against a number is an infinite error.
pub fn rel_err(x: &[f32], y: &[f32]) -> f32 {
    if x.len() != y.len() {
        return f32::INFINITY;
    }
    let mut mx = 0.0f32;
    let mut md = 0.0f32;
    for i in 0..x.len() {
        if x[i].is_nan() || y[i].is_nan() {
            if x[i].is_nan() != y[i].is_nan() {
                return f32::INFINITY;
            }
            continue;
        }
        mx = mx.max(x[i].abs());
        md = md.max((x[i] - y[i]).abs());
    }
    if mx == 0.0 {
        md
    } else {
        md / mx
    }
}

/// `(case, relative error, tolerance)` for each case of `b` against `reference`.
pub fn compare(reference: &[(String, Vec<f32>, f32)], b: &[(String, Vec<f32>, f32)]) -> Vec<(String, f32, f32)> {
    let mut out = Vec::new();
    for (name, rv, tol) in reference {
        match b.iter().find(|c| &c.0 == name) {
            Some((_, bv, _)) => out.push((name.clone(), rel_err(rv, bv), *tol)),
            None => out.push((name.clone(), f32::INFINITY, *tol)),
        }
    }
    out
}

/// Run each encoder op `reps` times at the sizes of a T-frame encoder layer,
/// for profiling a backend. `w` must come from [`build_weights`].
pub fn bench(o: &mut dyn Ops, tw: &TestWeights, t: usize, reps: usize) -> Result<(), EngineError> {
    let w = &tw.w;
    let mut rng = Rng::new(7);
    let a = o.arena_create();
    let x = o.buffer(a, 2 * t * 4096)?;
    let y = o.buffer(a, 2 * t * 4096)?;
    let qkv = o.buffer(a, t * 3 * D)?;
    let pos = o.buffer(a, (2 * t - 1) * D)?;
    o.write(x, &rng.fill(2 * t * 4096, 1.0))?;
    o.write(qkv, &rng.fill(t * 3 * D, 1.0))?;
    o.write(pos, &rng.fill((2 * t - 1) * D, 1.0))?;
    let names = ["matmul 1024->2048 silu", "layer_norm", "dwconv1d", "rel_attention", "glu"];
    for (kind, name) in names.iter().enumerate() {
        for _ in 0..reps {
            match kind {
                0 => o.matmul(x, &w[0], None, y, t, Act::Silu, 0.0),
                1 => o.layer_norm(x, y, t, D, &w[5], &w[6], 1e-5),
                2 => o.dwconv1d_bn_silu(x, y, t, D, &w[7], &w[8], &w[9]),
                3 => o.rel_attention(qkv, pos, &w[10], &w[11], y, t, 8, 128, 256),
                _ => o.glu(x, y, t, D),
            }
        }
        o.flush()?;
        eprint!("{:<24} {}", name, o.take_profile());
    }
    o.arena_free(a);
    Ok(())
}
