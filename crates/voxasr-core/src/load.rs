//! Loading helpers shared by the model definitions: GGUF tensors into a
//! [`WeightSink`] with their shapes checked, and the FastConformer encoder
//! (subsampling plus conformer blocks) under the `enc.*` tensor names that
//! the Parakeet and Sortformer GGUFs share.

use crate::conformer::{ConformerLayer, ConvNorm, Encoder, Norm, Subsampler};
use crate::gguf::{self, Gguf, TensorSource, TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};
use crate::ops::{DType, Weight, WeightSink};

pub fn dtype_of(t: u32) -> Option<DType> {
    match t {
        TYPE_F16 => Some(DType::F16),
        TYPE_F32 => Some(DType::F32),
        TYPE_Q8_0 => Some(DType::Q8_0),
        TYPE_Q4_K => Some(DType::Q4K),
        TYPE_Q5_K => Some(DType::Q5K),
        TYPE_Q6_K => Some(DType::Q6K),
        _ => None,
    }
}

/// A matrix weight from tensors `idx` stacked by rows (all the same type):
/// a view of the bulk-loaded file when the backend has one and the tensors
/// are adjacent, else uploaded from the source (borrowed when it is mapped).
pub fn mat_from(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, idx: &[usize], rows: usize, cols: usize) -> Result<Weight, String> {
    let ty = g.tensors[idx[0]].dtype;
    let same = idx.iter().all(|&i| g.tensors[i].dtype == ty);
    let adjacent = idx.windows(2).all(|p| g.tensors[p[0]].start + g.tensors[p[0]].nbytes == g.tensors[p[1]].start);
    let dtype = dtype_of(ty);
    let kquant = ty == TYPE_Q4_K || ty == TYPE_Q5_K || ty == TYPE_Q6_K;
    let effective_dt = if same && (ty == TYPE_F16 || ty == TYPE_Q8_0 || (kquant && cols % 256 == 0)) {
        dtype.unwrap()
    } else if same && ty == TYPE_BF16 && cols % 2 == 0 {
        DType::F16
    } else if same && gguf::is_q8_convertible(ty) && cols % 32 == 0 {
        DType::Q8_0
    } else if idx.iter().all(|&i| gguf::block_info(g.tensors[i].dtype).is_some()) {
        DType::F32
    } else {
        return Err(format!("{}: unsupported type {}", name, ty));
    };
    if let Some(w) = ops.take_cached(rows, cols, effective_dt) {
        return Ok(w);
    }
    if same && adjacent && ty != TYPE_F32 {
        if let Some(dt) = dtype {
            if let Some(w) = ops.weight_in_file(g.tensors[idx[0]].start, rows, cols, dt) {
                return Ok(w);
            }
        }
    }
    if same && (ty == TYPE_F16 || ty == TYPE_Q8_0 || (kquant && cols % 256 == 0)) {
        let mut owned: Vec<Vec<u8>> = Vec::new();
        let mut borrowed: Vec<&[u8]> = Vec::new();
        let all_borrowed = idx.iter().all(|&i| src.bytes(g.tensors[i].start as u64, g.tensors[i].nbytes).is_some());
        if all_borrowed {
            for &i in idx {
                if let Some(b) = src.bytes(g.tensors[i].start as u64, g.tensors[i].nbytes) {
                    borrowed.push(b);
                }
            }
        } else {
            for &i in idx {
                owned.push(g.tensor_vec(src, i)?);
            }
            for o in &owned {
                borrowed.push(o);
            }
        }
        let r = match ty {
            TYPE_F16 => ops.weight_f16(&borrowed, rows, cols),
            TYPE_Q8_0 => ops.weight_q8_0(&borrowed, rows, cols),
            _ => ops.weight_kquant(&borrowed, rows, cols, dtype.unwrap_or(DType::Q4K)),
        };
        return r.map_err(|e| format!("{}: {}", name, e));
    }
    if same && ty == TYPE_BF16 && cols % 2 == 0 {
        let mut f16 = Vec::with_capacity(rows * cols * 2);
        for &i in idx {
            let t = &g.tensors[i];
            if let Some(b) = src.bytes(t.start as u64, t.nbytes) {
                gguf::convert_bf16_to_f16(b, &mut f16);
            } else {
                let owned = g.tensor_vec(src, i)?;
                gguf::convert_bf16_to_f16(&owned, &mut f16);
            }
        }
        return ops.weight_f16(&[&f16], rows, cols).map_err(|e| format!("{}: {}", name, e));
    }
    if same && gguf::is_q8_convertible(ty) && cols % 32 == 0 {
        let mut q8 = Vec::with_capacity(rows * (cols / 32) * 34);
        for &i in idx {
            let t = &g.tensors[i];
            if let Some(b) = src.bytes(t.start as u64, t.nbytes) {
                gguf::convert_to_q8_0(ty, b, &mut q8)?;
            } else {
                let owned = g.tensor_vec(src, i)?;
                gguf::convert_to_q8_0(ty, &owned, &mut q8)?;
            }
        }
        return ops.weight_q8_0(&[&q8], rows, cols).map_err(|e| format!("{}: {}", name, e));
    }
    if idx.iter().any(|&i| gguf::block_info(g.tensors[i].dtype).is_none()) {
        return Err(format!("{}: unsupported type {}", name, ty));
    }
    let mut all: Vec<f32> = Vec::with_capacity(rows * cols);
    for &i in idx {
        all.extend_from_slice(&gguf::to_f32(g, src, i)?);
    }
    ops.weight_f32(&all, rows, cols).map_err(|e| format!("{}: {}", name, e))
}

pub fn mat(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, dims: &[u64], rows: usize, cols: usize) -> Result<Weight, String> {
    let i = g.expect(name, dims)?;
    mat_from(g, src, ops, name, &[i], rows, cols)
}

pub fn vecw(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, n: usize) -> Result<Weight, String> {
    let i = g.expect(name, &[n as u64])?;
    if let Some(w) = ops.take_cached(1, n, DType::F32) {
        return Ok(w);
    }
    let v = gguf::to_f32(g, src, i)?;
    ops.weight_f32(&v, 1, n).map_err(|e| format!("{}: {}", name, e))
}

pub fn host(g: &Gguf, src: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Vec<f32>, String> {
    let i = g.expect(name, dims)?;
    gguf::to_f32(g, src, i)
}

pub fn norm(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, prefix: &str, d: usize) -> Result<Norm, String> {
    Ok(Norm {
        gamma: vecw(g, src, ops, &format!("{}.weight", prefix), d)?,
        beta: vecw(g, src, ops, &format!("{}.bias", prefix), d)?,
    })
}

pub fn key_usize(g: &Gguf, k: &str) -> Result<usize, String> {
    Ok(g.get_u64(k)? as usize)
}

/// A binary16 tensor's bits, or `None` if it is stored as another type.
pub fn host_f16(g: &Gguf, src: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Option<Vec<u16>>, String> {
    let i = g.expect(name, dims)?;
    if g.tensors[i].dtype != gguf::TYPE_F16 {
        return Ok(None);
    }
    let bytes = g.tensor_vec(src, i)?;
    Ok(Some(bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect()))
}

/// A Q8_0 tensor's bytes, or `None` if it is stored as another type.
pub fn host_q8(g: &Gguf, src: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Option<Vec<u8>>, String> {
    let i = g.expect(name, dims)?;
    if g.tensors[i].dtype != gguf::TYPE_Q8_0 || g.tensors[i].dims[0] % 32 != 0 {
        return Ok(None);
    }
    Ok(Some(g.tensor_vec(src, i)?))
}

/// Hyperparameters of a FastConformer encoder, from the model's GGUF keys.
pub struct EncoderShape {
    pub n_layers: usize,
    pub d: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub kconv: usize,
    pub channels: usize,
    pub n_mels: usize,
    pub att_window: usize,
    /// The linear layers and the depthwise conv carry biases.
    pub use_bias: bool,
}

fn opt_vec(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, n: usize, on: bool) -> Result<Option<Weight>, String> {
    if on {
        Ok(Some(vecw(g, src, ops, name, n)?))
    } else {
        Ok(None)
    }
}

/// What sets a FastConformer variant apart from Parakeet's encoder (the
/// default): the cache-aware streaming models' LayerNorm conv module,
/// causal depthwise conv and chunked attention. Causal subsampling is read
/// from the shape of `enc.pre_encode.out.weight`.
#[derive(Clone, Debug, Default)]
pub struct EncoderVariant {
    /// The conv module normalizes with a LayerNorm (`conv_norm_type =
    /// layer_norm`) stored as `conv.bn.weight` / `conv.bn.bias`.
    pub conv_layer_norm: bool,
    /// Left context of the depthwise conv; `None` is centered.
    pub conv_left: Option<usize>,
    /// `chunked_limited` attention: (chunk size, chunks of left context).
    pub chunked: Option<(usize, usize)>,
}

/// The subsampling and conformer blocks under `enc.*`, every shape checked.
pub fn encoder(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, s: &EncoderShape) -> Result<Encoder, String> {
    encoder_with(g, src, ops, s, &EncoderVariant::default())
}

/// As `encoder`, for a FastConformer variant.
pub fn encoder_with(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, s: &EncoderShape, v: &EncoderVariant) -> Result<Encoder, String> {
    let (d, c, n_mels, heads, d_ff, kconv) = (s.d, s.channels, s.n_mels, s.heads, s.d_ff, s.kconv);
    if heads == 0 || d % heads != 0 || kconv % 2 != 1 {
        return Err(String::from("bad encoder hyperparameters"));
    }
    let conv_left = v.conv_left.unwrap_or((kconv - 1) / 2);
    if conv_left >= kconv {
        return Err(String::from("bad conv context"));
    }
    let d64 = d as u64;
    let c64 = c as u64;
    // Subsampling: the output layer's width tells padded (3 frequency
    // halvings of ceil(n / 2)) from causal (n / 2 + 1) convs.
    use crate::ops::{causal_s2_len, s2_len};
    let f3_sym = s2_len(s2_len(s2_len(n_mels)));
    let f3_causal = causal_s2_len(causal_s2_len(causal_s2_len(n_mels)));
    let oi = g.find("enc.pre_encode.out.weight")?;
    let causal_sub = g.tensors[oi].dims.first().copied() == Some((c * f3_causal) as u64) && f3_causal != f3_sym;
    let f3 = if causal_sub { f3_causal } else { f3_sym };
    let out_in = c * f3;
    let out_w = {
        g.expect("enc.pre_encode.out.weight", &[out_in as u64, d64])?;
        if let Some(w) = ops.take_cached(d, out_in, DType::F32) {
            w
        } else {
            // Reorder input columns from (channel, freq) to (freq, channel).
            let src = host(g, src, "enc.pre_encode.out.weight", &[out_in as u64, d64])?;
            let mut dst = vec![0.0f32; src.len()];
            let mut o = 0;
            while o < d {
                let mut ch = 0;
                while ch < c {
                    let mut f = 0;
                    while f < f3 {
                        dst[o * out_in + f * c + ch] = src[o * out_in + ch * f3 + f];
                        f += 1;
                    }
                    ch += 1;
                }
                o += 1;
            }
            ops.weight_f32(&dst, d, out_in).map_err(|e| format!("enc.pre_encode.out.weight: {}", e))?
        }
    };
    let sub = Subsampler {
        channels: c,
        conv0_w: mat(g, src, ops, "enc.pre_encode.conv.0.weight", &[3, 3, 1, c64], c, 9)?,
        conv0_b: vecw(g, src, ops, "enc.pre_encode.conv.0.bias", c)?,
        dw1_w: mat(g, src, ops, "enc.pre_encode.conv.2.weight", &[3, 3, 1, c64], c, 9)?,
        dw1_b: vecw(g, src, ops, "enc.pre_encode.conv.2.bias", c)?,
        pw1_w: mat(g, src, ops, "enc.pre_encode.conv.3.weight", &[1, 1, c64, c64], c, c)?,
        pw1_b: vecw(g, src, ops, "enc.pre_encode.conv.3.bias", c)?,
        dw2_w: mat(g, src, ops, "enc.pre_encode.conv.5.weight", &[3, 3, 1, c64], c, 9)?,
        dw2_b: vecw(g, src, ops, "enc.pre_encode.conv.5.bias", c)?,
        pw2_w: mat(g, src, ops, "enc.pre_encode.conv.6.weight", &[1, 1, c64, c64], c, c)?,
        pw2_b: vecw(g, src, ops, "enc.pre_encode.conv.6.bias", c)?,
        out_w,
        out_b: vecw(g, src, ops, "enc.pre_encode.out.bias", d)?,
    };

    let dk = d / heads;
    let b = s.use_bias;
    let mut layers: Vec<ConformerLayer> = Vec::with_capacity(s.n_layers);
    let mut li = 0;
    while li < s.n_layers {
        let p = format!("enc.blocks.{}", li);
        let qi = g.expect(&format!("{}.attn.linear_q.weight", p), &[d64, d64])?;
        let ki = g.expect(&format!("{}.attn.linear_k.weight", p), &[d64, d64])?;
        let vi = g.expect(&format!("{}.attn.linear_v.weight", p), &[d64, d64])?;
        let qkv = mat_from(g, src, ops, &format!("{}.attn.qkv", p), &[qi, ki, vi], 3 * d, d)?;
        let qkv_b = if b {
            g.expect(&format!("{}.attn.linear_q.bias", p), &[d64])?;
            g.expect(&format!("{}.attn.linear_k.bias", p), &[d64])?;
            g.expect(&format!("{}.attn.linear_v.bias", p), &[d64])?;
            if let Some(w) = ops.take_cached(1, 3 * d, DType::F32) {
                Some(w)
            } else {
                let mut all = host(g, src, &format!("{}.attn.linear_q.bias", p), &[d64])?;
                all.extend_from_slice(&host(g, src, &format!("{}.attn.linear_k.bias", p), &[d64])?);
                all.extend_from_slice(&host(g, src, &format!("{}.attn.linear_v.bias", p), &[d64])?);
                Some(ops.weight_f32(&all, 1, 3 * d).map_err(|e| format!("{}.attn.qkv bias: {}", p, e))?)
            }
        } else {
            None
        };
        let conv_norm = if v.conv_layer_norm {
            ConvNorm::Layer {
                norm: norm(g, src, ops, &format!("{}.conv.bn", p), d)?,
                dw_b: opt_vec(g, src, ops, &format!("{}.conv.depthwise.bias", p), d, b)?,
            }
        } else {
            g.expect(&format!("{}.conv.bn.weight", p), &[d64])?;
            g.expect(&format!("{}.conv.bn.bias", p), &[d64])?;
            g.expect(&format!("{}.conv.bn.running_mean", p), &[d64])?;
            g.expect(&format!("{}.conv.bn.running_var", p), &[d64])?;
            if b {
                g.expect(&format!("{}.conv.depthwise.bias", p), &[d64])?;
            }
            if let (Some(scale), Some(shift)) = (ops.take_cached(1, d, DType::F32), ops.take_cached(1, d, DType::F32)) {
                ConvNorm::Batch { scale, shift }
            } else {
                // Fold BatchNorm (eval mode) into a per-channel scale and shift; the
                // depthwise conv's bias, when there is one, goes into the shift:
                // BN(conv(x) + b) = conv(x) * scale + (b * scale + shift).
                let bw = host(g, src, &format!("{}.conv.bn.weight", p), &[d64])?;
                let bb = host(g, src, &format!("{}.conv.bn.bias", p), &[d64])?;
                let bm = host(g, src, &format!("{}.conv.bn.running_mean", p), &[d64])?;
                let bv = host(g, src, &format!("{}.conv.bn.running_var", p), &[d64])?;
                let dwb = if b { host(g, src, &format!("{}.conv.depthwise.bias", p), &[d64])? } else { vec![0.0f32; d] };
                let mut scale = vec![0.0f32; d];
                let mut shift = vec![0.0f32; d];
                let mut j = 0;
                while j < d {
                    let s = bw[j] / (bv[j] + 1e-5).sqrt();
                    scale[j] = s;
                    shift[j] = bb[j] - bm[j] * s + dwb[j] * s;
                    j += 1;
                }
                ConvNorm::Batch { scale: ops.weight_f32(&scale, 1, d)?, shift: ops.weight_f32(&shift, 1, d)? }
            }
        };
        let layer = ConformerLayer {
            norm_ff1: norm(g, src, ops, &format!("{}.norm_ff1", p), d)?,
            ff1_up: mat(g, src, ops, &format!("{}.ff1.linear1.weight", p), &[d64, d_ff as u64], d_ff, d)?,
            ff1_up_b: opt_vec(g, src, ops, &format!("{}.ff1.linear1.bias", p), d_ff, b)?,
            ff1_down: mat(g, src, ops, &format!("{}.ff1.linear2.weight", p), &[d_ff as u64, d64], d, d_ff)?,
            ff1_down_b: opt_vec(g, src, ops, &format!("{}.ff1.linear2.bias", p), d, b)?,
            norm_attn: norm(g, src, ops, &format!("{}.norm_attn", p), d)?,
            qkv,
            qkv_b,
            out: mat(g, src, ops, &format!("{}.attn.linear_out.weight", p), &[d64, d64], d, d)?,
            out_b: opt_vec(g, src, ops, &format!("{}.attn.linear_out.bias", p), d, b)?,
            pos: mat(g, src, ops, &format!("{}.attn.linear_pos.weight", p), &[d64, d64], d, d)?,
            bias_u: mat(g, src, ops, &format!("{}.attn.pos_bias_u", p), &[dk as u64, heads as u64], heads, dk)?,
            bias_v: mat(g, src, ops, &format!("{}.attn.pos_bias_v", p), &[dk as u64, heads as u64], heads, dk)?,
            norm_conv: norm(g, src, ops, &format!("{}.norm_conv", p), d)?,
            pw1: mat(g, src, ops, &format!("{}.conv.pointwise1.weight", p), &[1, d64, 2 * d64], 2 * d, d)?,
            pw1_b: opt_vec(g, src, ops, &format!("{}.conv.pointwise1.bias", p), 2 * d, b)?,
            dw: mat(g, src, ops, &format!("{}.conv.depthwise.weight", p), &[kconv as u64, 1, d64], d, kconv)?,
            conv_norm,
            pw2: mat(g, src, ops, &format!("{}.conv.pointwise2.weight", p), &[1, d64, d64], d, d)?,
            pw2_b: opt_vec(g, src, ops, &format!("{}.conv.pointwise2.bias", p), d, b)?,
            norm_ff2: norm(g, src, ops, &format!("{}.norm_ff2", p), d)?,
            ff2_up: mat(g, src, ops, &format!("{}.ff2.linear1.weight", p), &[d64, d_ff as u64], d_ff, d)?,
            ff2_up_b: opt_vec(g, src, ops, &format!("{}.ff2.linear1.bias", p), d_ff, b)?,
            ff2_down: mat(g, src, ops, &format!("{}.ff2.linear2.weight", p), &[d_ff as u64, d64], d, d_ff)?,
            ff2_down_b: opt_vec(g, src, ops, &format!("{}.ff2.linear2.bias", p), d, b)?,
            norm_out: norm(g, src, ops, &format!("{}.norm_out", p), d)?,
        };
        layers.push(layer);
        li += 1;
    }
    Ok(Encoder { att_window: s.att_window, chunked: v.chunked, conv_left, causal_sub, d_model: d, heads, d_ff, n_mels, sub, layers })
}
