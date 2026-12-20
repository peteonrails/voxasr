//! Parakeet TDT model definition: reads hyperparameters and tensors from the
//! GGUF, checks every shape against the hyperparameters, and builds the
//! shared conformer encoder plus the TDT head. Tensor names and shapes are
//! the GGUF file's own; the math is NeMo's (see conformer.rs, tdt.rs).

use crate::conformer::{ConformerLayer, Encoder, Norm, Subsampler};
use crate::gguf::{self, Gguf, TensorSource, TYPE_F16, TYPE_F32, TYPE_Q8_0};
use crate::mel::MelConfig;
use crate::ops::{DType, Weight, WeightSink};
use crate::tdt::{Emission, Lstm, Packed, TdtHead};

/// Local attention for full-context Parakeet models: keys within 256
/// encoder frames (20.5 s) of each query. NeMo's long-form setting for these
/// models (`rel_pos_local_attn` with context [256, 256]); it changes nothing
/// up to 257 frames, and it is what transcribe.cpp 0.5.2's transcripts
/// show on longer clips (measured, see PROVENANCE.md).
pub const DEFAULT_ATT_WINDOW: usize = 256;

pub struct Parakeet {
    pub encoder: Encoder,
    pub joint_enc_w: Weight,
    pub joint_enc_b: Weight,
    pub head: TdtHead,
    pub mel: MelConfig,
    pub vocab: Vec<String>,
}

fn dtype_of(t: u32) -> Option<DType> {
    match t {
        TYPE_F16 => Some(DType::F16),
        TYPE_F32 => Some(DType::F32),
        TYPE_Q8_0 => Some(DType::Q8_0),
        _ => None,
    }
}

/// A matrix weight from tensors `idx` stacked by rows (all the same type):
/// a view of the bulk-loaded file when the backend has one and the tensors
/// are adjacent, else uploaded from the source (borrowed when it is mapped).
fn mat_from(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, idx: &[usize], rows: usize, cols: usize) -> Result<Weight, String> {
    let ty = g.tensors[idx[0]].dtype;
    let same = idx.iter().all(|&i| g.tensors[i].dtype == ty);
    let adjacent = idx.windows(2).all(|p| g.tensors[p[0]].start + g.tensors[p[0]].nbytes == g.tensors[p[1]].start);
    let dtype = dtype_of(ty);
    if same && adjacent && ty != TYPE_F32 {
        if let Some(dt) = dtype {
            if let Some(w) = ops.weight_in_file(g.tensors[idx[0]].start, rows, cols, dt) {
                return Ok(w);
            }
        }
    }
    if same && (ty == TYPE_F16 || ty == TYPE_Q8_0) {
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
        let r = if ty == TYPE_F16 { ops.weight_f16(&borrowed, rows, cols) } else { ops.weight_q8_0(&borrowed, rows, cols) };
        return r.map_err(|e| format!("{}: {}", name, e));
    }
    if dtype.is_none() {
        return Err(format!("{}: unsupported type {}", name, ty));
    }
    let mut all: Vec<f32> = Vec::with_capacity(rows * cols);
    for &i in idx {
        all.extend_from_slice(&gguf::to_f32(g, src, i)?);
    }
    ops.weight_f32(&all, rows, cols).map_err(|e| format!("{}: {}", name, e))
}

fn mat(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, dims: &[u64], rows: usize, cols: usize) -> Result<Weight, String> {
    let i = g.expect(name, dims)?;
    mat_from(g, src, ops, name, &[i], rows, cols)
}

fn vecw(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, n: usize) -> Result<Weight, String> {
    let i = g.expect(name, &[n as u64])?;
    let v = gguf::to_f32(g, src, i)?;
    ops.weight_f32(&v, 1, n).map_err(|e| format!("{}: {}", name, e))
}

fn host(g: &Gguf, src: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Vec<f32>, String> {
    let i = g.expect(name, dims)?;
    gguf::to_f32(g, src, i)
}

/// A binary16 tensor's bits, or `None` if it is stored as another type.
fn host_f16(g: &Gguf, src: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Option<Vec<u16>>, String> {
    let i = g.expect(name, dims)?;
    if g.tensors[i].dtype != gguf::TYPE_F16 {
        return Ok(None);
    }
    let bytes = g.tensor_vec(src, i)?;
    Ok(Some(bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect()))
}

/// A Q8_0 tensor's bytes, or `None` if it is stored as another type.
fn host_q8(g: &Gguf, src: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Option<Vec<u8>>, String> {
    let i = g.expect(name, dims)?;
    if g.tensors[i].dtype != gguf::TYPE_Q8_0 || g.tensors[i].dims[0] % 32 != 0 {
        return Ok(None);
    }
    Ok(Some(g.tensor_vec(src, i)?))
}

/// A head matrix `[n][k]` (ggml dims `[k, n]`): binary16 and Q8_0 keep their
/// type (the decoder reads them every step, so bytes are time); other types
/// become f32.
fn host_mat(g: &Gguf, src: &dyn TensorSource, name: &str, n: usize, k: usize, par: &dyn crate::par::Parallel) -> Result<Packed, String> {
    let dims = [k as u64, n as u64];
    if let Some(w) = host_f16(g, src, name, &dims)? {
        return Ok(Packed::new_f16_on(&w, n, k, par));
    }
    if let Some(w) = host_q8(g, src, name, &dims)? {
        return Ok(Packed::new_q8_on(&w, n, k, par));
    }
    Ok(Packed::new_on(&host(g, src, name, &dims)?, n, k, par))
}

fn norm(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, prefix: &str, d: usize) -> Result<Norm, String> {
    Ok(Norm {
        gamma: vecw(g, src, ops, &format!("{}.weight", prefix), d)?,
        beta: vecw(g, src, ops, &format!("{}.bias", prefix), d)?,
    })
}

fn key_usize(g: &Gguf, k: &str) -> Result<usize, String> {
    Ok(g.get_u64(k)? as usize)
}

/// Load the model's weights into `ops`. `host_head` also loads the TDT
/// head's weights as F32 on the host, for decoding on the CPU.
pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, host_head: bool) -> Result<Parakeet, String> {
    load_on(g, src, ops, host_head, &crate::par::Serial)
}

/// As `load`, packing the host head's matrices on `par`.
pub fn load_on(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, host_head: bool, par: &dyn crate::par::Parallel) -> Result<Parakeet, String> {
    if g.get_str("general.architecture")? != "parakeet" {
        return Err(String::from("not a parakeet model"));
    }
    if g.get_str("stt.parakeet.head_kind")? != "tdt" {
        return Err(String::from("only the TDT head is supported"));
    }
    let n_layers = key_usize(g, "stt.parakeet.encoder.n_layers")?;
    let d = key_usize(g, "stt.parakeet.encoder.d_model")?;
    let heads = key_usize(g, "stt.parakeet.encoder.n_heads")?;
    let d_ff = key_usize(g, "stt.parakeet.encoder.d_ff")?;
    let kconv = key_usize(g, "stt.parakeet.encoder.conv_kernel")?;
    let sub_factor = key_usize(g, "stt.parakeet.encoder.subsampling_factor")?;
    let c = key_usize(g, "stt.parakeet.encoder.subsampling_channels")?;
    let n_mels = key_usize(g, "stt.frontend.num_mels")?;
    if sub_factor != 8 {
        return Err(String::from("only 8x subsampling is supported"));
    }
    if g.get_bool("stt.parakeet.encoder.use_bias")? || g.get_bool("stt.parakeet.encoder.xscaling")? {
        return Err(String::from("encoder biases / xscaling are not supported yet"));
    }
    if g.get_i64("stt.parakeet.encoder.att_context_left")? != -1 || g.get_i64("stt.parakeet.encoder.att_context_right")? != -1 {
        return Err(String::from("only full-context attention is supported"));
    }
    if g.get_str("stt.parakeet.encoder.conv_norm_type")? != "batch_norm" {
        return Err(String::from("only batch_norm conv norm is supported"));
    }
    if heads == 0 || d % heads != 0 || kconv % 2 != 1 {
        return Err(String::from("bad encoder hyperparameters"));
    }
    let mel = MelConfig {
        sample_rate: key_usize(g, "stt.frontend.sample_rate")?,
        n_fft: key_usize(g, "stt.frontend.n_fft")?,
        win_length: key_usize(g, "stt.frontend.win_length")?,
        hop: key_usize(g, "stt.frontend.hop_length")?,
        n_mels,
        f_min: g.get_f64("stt.frontend.f_min")?,
        f_max: g.get_f64("stt.frontend.f_max")?,
        preemph: g.get_f64("stt.frontend.pre_emphasis")? as f32,
    };
    if g.get_str("stt.frontend.normalize")? != "per_feature" || g.get_str("stt.frontend.window")? != "hann" {
        return Err(String::from("unsupported frontend settings"));
    }
    let d64 = d as u64;
    let c64 = c as u64;

    // Subsampling.
    let f3 = crate::ops::s2_len(crate::ops::s2_len(crate::ops::s2_len(n_mels)));
    let out_in = c * f3;
    let out_w = {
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
    let mut layers: Vec<ConformerLayer> = Vec::with_capacity(n_layers);
    let mut li = 0;
    while li < n_layers {
        let p = format!("enc.blocks.{}", li);
        let qi = g.expect(&format!("{}.attn.linear_q.weight", p), &[d64, d64])?;
        let ki = g.expect(&format!("{}.attn.linear_k.weight", p), &[d64, d64])?;
        let vi = g.expect(&format!("{}.attn.linear_v.weight", p), &[d64, d64])?;
        let qkv = mat_from(g, src, ops, &format!("{}.attn.qkv", p), &[qi, ki, vi], 3 * d, d)?;
        // Fold BatchNorm (eval mode) into a per-channel scale and shift.
        let bw = host(g, src, &format!("{}.conv.bn.weight", p), &[d64])?;
        let bb = host(g, src, &format!("{}.conv.bn.bias", p), &[d64])?;
        let bm = host(g, src, &format!("{}.conv.bn.running_mean", p), &[d64])?;
        let bv = host(g, src, &format!("{}.conv.bn.running_var", p), &[d64])?;
        let mut scale = vec![0.0f32; d];
        let mut shift = vec![0.0f32; d];
        let mut j = 0;
        while j < d {
            let s = bw[j] / (bv[j] + 1e-5).sqrt();
            scale[j] = s;
            shift[j] = bb[j] - bm[j] * s;
            j += 1;
        }
        let layer = ConformerLayer {
            norm_ff1: norm(g, src, ops, &format!("{}.norm_ff1", p), d)?,
            ff1_up: mat(g, src, ops, &format!("{}.ff1.linear1.weight", p), &[d64, d_ff as u64], d_ff, d)?,
            ff1_down: mat(g, src, ops, &format!("{}.ff1.linear2.weight", p), &[d_ff as u64, d64], d, d_ff)?,
            norm_attn: norm(g, src, ops, &format!("{}.norm_attn", p), d)?,
            qkv,
            out: mat(g, src, ops, &format!("{}.attn.linear_out.weight", p), &[d64, d64], d, d)?,
            pos: mat(g, src, ops, &format!("{}.attn.linear_pos.weight", p), &[d64, d64], d, d)?,
            bias_u: mat(g, src, ops, &format!("{}.attn.pos_bias_u", p), &[dk as u64, heads as u64], heads, dk)?,
            bias_v: mat(g, src, ops, &format!("{}.attn.pos_bias_v", p), &[dk as u64, heads as u64], heads, dk)?,
            norm_conv: norm(g, src, ops, &format!("{}.norm_conv", p), d)?,
            pw1: mat(g, src, ops, &format!("{}.conv.pointwise1.weight", p), &[1, d64, 2 * d64], 2 * d, d)?,
            dw: mat(g, src, ops, &format!("{}.conv.depthwise.weight", p), &[kconv as u64, 1, d64], d, kconv)?,
            bn_scale: ops.weight_f32(&scale, 1, d)?,
            bn_shift: ops.weight_f32(&shift, 1, d)?,
            pw2: mat(g, src, ops, &format!("{}.conv.pointwise2.weight", p), &[1, d64, d64], d, d)?,
            norm_ff2: norm(g, src, ops, &format!("{}.norm_ff2", p), d)?,
            ff2_up: mat(g, src, ops, &format!("{}.ff2.linear1.weight", p), &[d64, d_ff as u64], d_ff, d)?,
            ff2_down: mat(g, src, ops, &format!("{}.ff2.linear2.weight", p), &[d_ff as u64, d64], d, d_ff)?,
            norm_out: norm(g, src, ops, &format!("{}.norm_out", p), d)?,
        };
        layers.push(layer);
        li += 1;
    }

    // TDT head.
    let hidden = key_usize(g, "stt.parakeet.predictor.hidden")?;
    let pred_layers = key_usize(g, "stt.parakeet.predictor.n_layers")?;
    let vocab_n = key_usize(g, "stt.parakeet.predictor.vocab")?;
    let jh = key_usize(g, "stt.parakeet.joint.hidden")?;
    let n_extra = key_usize(g, "stt.parakeet.joint.num_extra_outputs")?;
    let durations_raw = g.get_ints("stt.parakeet.tdt.durations")?;
    let max_symbols = key_usize(g, "stt.parakeet.tdt.max_symbols")?;
    let blank = key_usize(g, "tokenizer.ggml.blank_token_id")?;
    if g.get_str("stt.parakeet.joint.activation")? != "relu" {
        return Err(String::from("only a relu joint is supported"));
    }
    if durations_raw.len() != n_extra || blank >= vocab_n || max_symbols == 0 {
        return Err(String::from("bad TDT hyperparameters"));
    }
    let mut durations: Vec<usize> = Vec::new();
    for &x in &durations_raw {
        if x < 0 {
            return Err(String::from("negative TDT duration"));
        }
        durations.push(x as usize);
    }
    let h64 = hidden as u64;
    let mut lstm: Vec<Lstm> = Vec::new();
    let mut l = 0;
    while host_head && l < pred_layers {
        let (nx, nh) = (format!("pred.lstm.{}.Wx", l), format!("pred.lstm.{}.Wh", l));
        let bias = host(g, src, &format!("pred.lstm.{}.bias", l), &[4 * h64])?;
        let dims = [h64, 4 * h64];
        let f16 = (host_f16(g, src, &nx, &dims)?, host_f16(g, src, &nh, &dims)?);
        let q8 = (host_q8(g, src, &nx, &dims)?, host_q8(g, src, &nh, &dims)?);
        match (f16, q8) {
            ((Some(wx), Some(wh)), _) => lstm.push(Lstm::new_f16(&wx, &wh, bias, hidden, hidden, par)),
            (_, (Some(wx), Some(wh))) => lstm.push(Lstm::new_q8(&wx, &wh, bias, hidden, hidden, par)),
            _ => {
                let wx = host(g, src, &nx, &[h64, 4 * h64])?;
                let wh = host(g, src, &nh, &[h64, 4 * h64])?;
                lstm.push(Lstm::new(&wx, &wh, bias, hidden, hidden, par));
            }
        }
        l += 1;
    }
    let n_out = (vocab_n + n_extra) as u64;
    let head = TdtHead {
        hidden,
        joint_hidden: jh,
        vocab: vocab_n,
        blank,
        durations,
        max_symbols,
        embed: if host_head { host(g, src, "pred.embed.weight", &[h64, vocab_n as u64])? } else { Vec::new() },
        lstm,
        pred_w: if host_head { host_mat(g, src, "joint.pred.weight", jh, hidden, par)? } else { Packed::empty() },
        pred_b: if host_head { host(g, src, "joint.pred.bias", &[jh as u64])? } else { Vec::new() },
        out_w: if host_head { host_mat(g, src, "joint.out.weight", n_out as usize, jh, par)? } else { Packed::empty() },
        out_b: host(g, src, "joint.out.bias", &[n_out])?,
    };
    let joint_enc_w = mat(g, src, ops, "joint.enc.weight", &[d64, jh as u64], jh, d)?;
    let joint_enc_b = vecw(g, src, ops, "joint.enc.bias", jh)?;
    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    if vocab.len() != vocab_n {
        return Err(String::from("vocabulary size does not match the predictor"));
    }
    Ok(Parakeet {
        encoder: Encoder { att_window: DEFAULT_ATT_WINDOW, d_model: d, heads, d_ff, n_mels, sub, layers },
        joint_enc_w,
        joint_enc_b,
        head,
        mel,
        vocab,
    })
}

/// SentencePiece-style detokenization: U+2581 starts a word; special
/// tokens (`<...>`) are dropped. Works on bytes (U+2581 is E2 96 81).
/// A word with its time span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    pub text: String,
    pub t0_ms: i64,
    pub t1_ms: i64,
}

impl Parakeet {
    /// One encoder frame in milliseconds, as a fraction (numerator,
    /// denominator): subsampling (8) x mel hop / sample rate; 80 ms for
    /// Parakeet's 160-sample hop at 16 kHz.
    pub fn frame_ms(&self) -> (i64, i64) {
        ((8 * self.mel.hop * 1000) as i64, self.mel.sample_rate.max(1) as i64)
    }
}

fn is_special(piece: &str) -> bool {
    let b = piece.as_bytes();
    b.len() >= 2 && b[0] == b'<' && b[b.len() - 1] == b'>'
}

/// Word timestamps from TDT emissions, after NeMo's TDT timestamps: a token
/// spans `[frame, frame + duration)` frames (zero width when the duration
/// is 0); special `<...>` tokens are dropped; a word starts at the first
/// token and at every piece that begins with U+2581, runs from its first
/// token's start to its last token's end, and its text is its tokens
/// detokenized and trimmed. Words whose text is empty are dropped.
pub fn words(vocab: &[String], emissions: &[Emission], frame_ms: (i64, i64)) -> Vec<Word> {
    let at = |frame: usize| frame as i64 * frame_ms.0 / frame_ms.1;
    let mut out: Vec<Word> = Vec::new();
    let mut span: Vec<usize> = Vec::new();
    let (mut t0, mut t1) = (0i64, 0i64);
    let flush = |span: &mut Vec<usize>, t0: i64, t1: i64, out: &mut Vec<Word>| {
        if !span.is_empty() {
            let text = detokenize(vocab, span);
            if !text.is_empty() {
                out.push(Word { text, t0_ms: t0, t1_ms: t1 });
            }
            span.clear();
        }
    };
    for e in emissions {
        let Some(piece) = vocab.get(e.token) else { continue };
        if is_special(piece) {
            continue;
        }
        if span.is_empty() || piece.starts_with('\u{2581}') {
            flush(&mut span, t0, t1, &mut out);
            t0 = at(e.frame);
        }
        span.push(e.token);
        t1 = at(e.frame + e.duration);
    }
    flush(&mut span, t0, t1, &mut out);
    out
}

pub fn detokenize(vocab: &[String], tokens: &[usize]) -> String {
    let mut out: Vec<u8> = Vec::new();
    for &t in tokens {
        if t >= vocab.len() {
            continue;
        }
        let b = vocab[t].as_bytes();
        if b.len() >= 2 && b[0] == b'<' && b[b.len() - 1] == b'>' {
            continue;
        }
        let mut i = 0;
        while i < b.len() {
            if i + 2 < b.len() && b[i] == 0xe2 && b[i + 1] == 0x96 && b[i + 2] == 0x81 {
                out.push(b' ');
                i += 3;
            } else {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    let mut start = 0;
    while start < out.len() && out[start] == b' ' {
        start += 1;
    }
    let mut end = out.len();
    while end > start && out[end - 1] == b' ' {
        end -= 1;
    }
    let mut trimmed: Vec<u8> = Vec::with_capacity(end - start);
    let mut i = start;
    while i < end {
        trimmed.push(out[i]);
        i += 1;
    }
    String::from_utf8(trimmed).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_group_pieces_and_time_them() {
        let vocab: Vec<String> = ["<unk>", "\u{2581}Hel", "lo", ",", "\u{2581}world", ".", "<|endoftext|>", "\u{2581}"].iter().map(|s| s.to_string()).collect();
        let e = |token, frame, duration| Emission { token, frame, duration };
        // "▁Hel" "lo" "," at frames 2-4, a special token, "▁world" with a
        // zero duration, "." two frames later, then a bare "▁" (empty).
        let em = [e(1, 2, 1), e(2, 3, 1), e(3, 4, 0), e(6, 4, 1), e(4, 6, 0), e(5, 8, 2), e(7, 11, 1)];
        let w = words(&vocab, &em, (8 * 160 * 1000, 16000));
        assert_eq!(
            w,
            vec![Word { text: String::from("Hello,"), t0_ms: 160, t1_ms: 320 }, Word { text: String::from("world."), t0_ms: 480, t1_ms: 800 }]
        );
        assert_eq!(detokenize(&vocab, &em.iter().map(|e| e.token).collect::<Vec<_>>()), "Hello, world.");
        // A first token without U+2581 still starts a word.
        let w = words(&vocab, &[e(2, 0, 1), e(1, 1, 1)], (80, 1));
        assert_eq!(w, vec![Word { text: String::from("lo"), t0_ms: 0, t1_ms: 80 }, Word { text: String::from("Hel"), t0_ms: 80, t1_ms: 160 }]);
    }
}
