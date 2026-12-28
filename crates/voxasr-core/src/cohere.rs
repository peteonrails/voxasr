//! Cohere Transcribe (`general.architecture = cohere_asr`): a FastConformer
//! encoder (conformer.rs, with biases), a linear projection to the decoder
//! width, and a pre-LN Transformer decoder decoded greedily, token by token,
//! with a cache of each layer's keys and values.
//!
//! Decoder, per the model's published config (`transf_decoder`: pre_ln,
//! relu, 8 layers of 1024, 8 heads, learn_positional_encodings false) and the
//! graph of its published ONNX export (`decoder_model_merged.onnx`):
//!
//! ```text
//! x = LN_embed(E[token] + P[position])            P: the fixed table in the file
//! per layer: x += SelfAttn(LN x)  (causal, keys and values cached)
//!            x += CrossAttn(LN x, enc)  (enc = encoder output projected to 1024)
//!            x += W2 relu(W1 LN x)
//! logits = LN_final(x) . E^T + b                  (the head is tied to E)
//! ```
//!
//! Attention scales scores by 1/sqrt(128); every LayerNorm uses eps 1e-5.
//! Tensor names, shapes and hyperparameter keys are the GGUF file's own.

use crate::conformer::{Encoder, Norm};
use crate::gguf::{self, Gguf, TensorSource};
use crate::load::{self, host, key_usize, mat, mat_from, norm, vecw, EncoderShape};
use crate::mel::MelConfig;
use crate::ops::{Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};

const EPS: f32 = 1e-5;

pub struct DecLayer {
    pub norm_self: Norm,
    pub self_q: Weight,
    pub self_q_b: Weight,
    /// Self-attention keys and values stacked: [2d][d].
    pub self_kv: Weight,
    pub self_kv_b: Weight,
    pub self_out: Weight,
    pub self_out_b: Weight,
    pub norm_cross: Norm,
    pub cross_q: Weight,
    pub cross_q_b: Weight,
    /// Cross-attention keys and values stacked: [2d][d].
    pub cross_kv: Weight,
    pub cross_kv_b: Weight,
    pub cross_out: Weight,
    pub cross_out_b: Weight,
    pub norm_ff: Norm,
    pub ff_in: Weight,
    pub ff_in_b: Weight,
    pub ff_out: Weight,
    pub ff_out_b: Weight,
}

enum HostBytes {
    Owned(Vec<u8>),
    Shared {
        backing: std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>,
        start: usize,
        len: usize,
    },
}

impl HostBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            HostBytes::Owned(v) => v,
            HostBytes::Shared { backing, start, len } => &backing.as_ref().as_ref()[*start..*start + *len],
        }
    }
}

/// A matrix's rows on the host, as stored, for embedding lookups.
pub struct HostRows {
    bytes: HostBytes,
    dtype: u32,
    cols: usize,
}

impl HostRows {
    /// Load a `[rows][cols]` tensor's raw bytes from GGUF for host embedding lookups.
    pub fn from_gguf(g: &Gguf, src: &dyn TensorSource, name: &str, rows: usize, cols: usize) -> Result<Self, String> {
        let i = g.expect(name, &[cols as u64, rows as u64])?;
        let t = &g.tensors[i];
        let dtype = t.dtype;
        if !matches!(dtype, gguf::TYPE_F32 | gguf::TYPE_F16 | gguf::TYPE_Q8_0 | gguf::TYPE_Q4_K | gguf::TYPE_Q5_K | gguf::TYPE_Q6_K) {
            return Err(format!("{}: unsupported type", name));
        }
        let bytes = if let Some((backing, start)) = src.shared_bytes(t.start as u64, t.nbytes) {
            HostBytes::Shared { backing, start, len: t.nbytes }
        } else {
            HostBytes::Owned(g.tensor_vec(src, i)?)
        };
        Ok(HostRows { bytes, dtype, cols })
    }

    /// Row `r`, dequantized as `gguf::to_f32` would.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let c = self.cols;
        let bytes = self.bytes.as_slice();
        match self.dtype {
            gguf::TYPE_F32 => {
                for i in 0..c {
                    let b = 4 * (r * c + i);
                    out[i] = f32::from_le_bytes([bytes[b], bytes[b + 1], bytes[b + 2], bytes[b + 3]]);
                }
            }
            gguf::TYPE_F16 => {
                for i in 0..c {
                    let b = 2 * (r * c + i);
                    out[i] = gguf::f16_to_f32((bytes[b] as u16) | ((bytes[b + 1] as u16) << 8));
                }
            }
            gguf::TYPE_Q8_0 => {
                let row = &bytes[r * c / 32 * 34..(r + 1) * c / 32 * 34];
                for (bi, blk) in row.chunks(34).enumerate() {
                    let d = gguf::f16_to_f32((blk[0] as u16) | ((blk[1] as u16) << 8));
                    for i in 0..32 {
                        out[bi * 32 + i] = d * (blk[2 + i] as i8 as f32);
                    }
                }
            }
            _ => {
                let bs = match self.dtype {
                    gguf::TYPE_Q4_K => crate::kquant::Q4K_BLOCK,
                    gguf::TYPE_Q5_K => crate::kquant::Q5K_BLOCK,
                    _ => crate::kquant::Q6K_BLOCK,
                };
                let row = &bytes[r * c / 256 * bs..(r + 1) * c / 256 * bs];
                for (bi, blk) in row.chunks(bs).enumerate() {
                    let o = &mut out[bi * 256..(bi + 1) * 256];
                    match self.dtype {
                        gguf::TYPE_Q4_K => crate::kquant::dequant_q4k(blk, o),
                        gguf::TYPE_Q5_K => crate::kquant::dequant_q5k(blk, o),
                        _ => crate::kquant::dequant_q6k(blk, o),
                    }
                }
            }
        }
    }
}

pub struct Cohere {
    pub mel: MelConfig,
    /// The file's own mel filterbank [n_mels][n_bins] and window, when it
    /// has them (see `Frontend::set_tables`).
    pub mel_filters: Option<Vec<f32>>,
    pub mel_window: Option<Vec<f32>>,
    pub encoder: Encoder,
    /// Encoder output to decoder width: [d][d_enc].
    pub proj: Weight,
    pub proj_b: Weight,
    pub d: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub max_seq: usize,
    pub vocab_n: usize,
    /// Token embeddings [vocab][d], also the head.
    pub embed: Weight,
    pub embed_rows: HostRows,
    /// Fixed positions [max_seq][d].
    pub pos: Vec<f32>,
    pub embed_norm: Norm,
    pub layers: Vec<DecLayer>,
    pub final_norm: Norm,
    pub head: Weight,
    pub head_b: Weight,
    pub vocab: Vec<String>,
    pub eos: usize,
    /// The decoder prompt (language, punctuation, ...): see `prompt`.
    pub prompt: Vec<usize>,
}

/// The id of token `piece`, if the vocabulary has it.
pub fn token_id(vocab: &[String], piece: &str) -> Option<usize> {
    vocab.iter().position(|v| v == piece)
}

/// The decoder prompt for `lang` (an ISO 639-1 code), in the model's prompt
/// format: `<|startofcontext|><|startoftranscript|><|emo:undefined|>
/// <|lang|><|lang|><|pnc|><|noitn|><|notimestamp|><|nodiarize|>`, the
/// defaults in the model's published config (`prompt_defaults`), with
/// punctuation on and no inverse text normalization.
pub fn prompt(vocab: &[String], lang: &str) -> Result<Vec<usize>, String> {
    let l = format!("<|{}|>", lang);
    let pieces = ["<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>", &l, &l, "<|pnc|>", "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>"];
    let mut out = Vec::with_capacity(pieces.len());
    for p in pieces {
        match token_id(vocab, p) {
            Some(i) => out.push(i),
            None => return Err(format!("the vocabulary has no {} token", p)),
        }
    }
    Ok(out)
}

/// Text from tokens: special tokens (`<|...|>`, `<unk>`, `<pad>`) dropped,
/// byte tokens (`<0xHH>`) as bytes, U+2581 as a space, trimmed.
pub fn detokenize(vocab: &[String], tokens: &[usize]) -> String {
    let mut bytes: Vec<u8> = Vec::new();
    for &t in tokens {
        let Some(p) = vocab.get(t) else { continue };
        if (p.starts_with("<|") && p.ends_with("|>")) || p == "<unk>" || p == "<pad>" {
            continue;
        }
        let b = p.as_bytes();
        if b.len() == 6 && p.starts_with("<0x") && p.ends_with('>') {
            if let Ok(v) = u8::from_str_radix(&p[3..5], 16) {
                bytes.push(v);
                continue;
            }
        }
        for ch in p.chars() {
            if ch == '\u{2581}' {
                bytes.push(b' ');
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    String::from_utf8_lossy(&bytes).trim().to_string()
}

fn cat_bias(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, names: &[String], d: usize) -> Result<Weight, String> {
    let mut all: Vec<f32> = Vec::with_capacity(names.len() * d);
    for n in names {
        all.extend_from_slice(&host(g, src, n, &[d as u64])?);
    }
    ops.weight_f32(&all, 1, all.len()).map_err(|e| format!("{}: {}", names[0], e))
}

fn stacked(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, names: &[String], d: usize) -> Result<Weight, String> {
    let mut idx = Vec::new();
    for n in names {
        idx.push(g.expect(n, &[d as u64, d as u64])?);
    }
    mat_from(g, src, ops, &names[0], &idx, names.len() * d, d)
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Cohere, String> {
    if g.get_str("general.architecture")? != "cohere_asr" {
        return Err(String::from("not a cohere_asr model"));
    }
    let k = |s: &str| key_usize(g, &format!("stt.cohere.{}", s));
    if k("encoder.subsampling_factor")? != 8 {
        return Err(String::from("only 8x subsampling is supported"));
    }
    if g.get_str("stt.cohere.decoder.activation")? != "relu" {
        return Err(String::from("only a relu decoder is supported"));
    }
    if g.get_str("stt.frontend.normalize")? != "per_feature" || g.get_str("stt.frontend.window")? != "hann" {
        return Err(String::from("unsupported frontend settings"));
    }
    let n_mels = key_usize(g, "stt.frontend.num_mels")?;
    let mel = MelConfig {
        sample_rate: key_usize(g, "stt.frontend.sample_rate")?,
        n_fft: key_usize(g, "stt.frontend.n_fft")?,
        win_length: key_usize(g, "stt.frontend.win_length")?,
        hop: key_usize(g, "stt.frontend.hop_length")?,
        n_mels,
        f_min: g.get_f64("stt.frontend.f_min")?,
        f_max: g.get_f64("stt.frontend.f_max")?,
        preemph: g.get_f64("stt.frontend.pre_emphasis")? as f32,
        normalize: true,
    };
    let shape = EncoderShape {
        n_layers: k("encoder.n_layers")?,
        d: k("encoder.d_model")?,
        heads: k("encoder.n_heads")?,
        d_ff: k("encoder.d_ff")?,
        kconv: k("encoder.conv_kernel")?,
        channels: k("encoder.subsampling_channels")?,
        n_mels,
        att_window: 0,
        use_bias: g.get_bool("stt.cohere.encoder.use_bias")?,
    };
    let n_bins = (mel.n_fft / 2 + 1) as u64;
    let mel_filters = if g.find("frontend.mel_filterbank").is_ok() { Some(host(g, src, "frontend.mel_filterbank", &[n_bins, n_mels as u64])?) } else { None };
    let mel_window = if g.find("frontend.window").is_ok() { Some(host(g, src, "frontend.window", &[mel.win_length as u64])?) } else { None };
    let encoder = load::encoder(g, src, ops, &shape)?;
    let d_enc = shape.d;
    let d = k("decoder.hidden_size")?;
    let heads = k("decoder.n_heads")?;
    let d_ff = k("decoder.inner_size")?;
    let n_layers = k("decoder.n_layers")?;
    let max_seq = k("decoder.max_seq_len")?;
    if heads == 0 || d % heads != 0 {
        return Err(String::from("bad decoder hyperparameters"));
    }
    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    let vocab_n = vocab.len();
    let (d64, v64) = (d as u64, vocab_n as u64);
    let proj = mat(g, src, ops, "enc_dec_proj.weight", &[d_enc as u64, d64], d, d_enc)?;
    let proj_b = vecw(g, src, ops, "enc_dec_proj.bias", d)?;
    let embed = mat(g, src, ops, "dec.embed.token.weight", &[d64, v64], vocab_n, d)?;
    let embed_rows = HostRows::from_gguf(g, src, "dec.embed.token.weight", vocab_n, d)?;
    let head = if g.get_bool("stt.cohere.head.tied_weights")? { embed } else { mat(g, src, ops, "head.weight", &[d64, v64], vocab_n, d)? };
    let pos = host(g, src, "dec.embed.pos_enc", &[d64, max_seq as u64])?;
    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let p = |s: &str| format!("dec.blocks.{}.{}", l, s);
        let ff_in = mat(g, src, ops, &p("ff.dense_in.weight"), &[d64, d_ff as u64], d_ff, d)?;
        let ff_out = mat(g, src, ops, &p("ff.dense_out.weight"), &[d_ff as u64, d64], d, d_ff)?;
        layers.push(DecLayer {
            norm_self: norm(g, src, ops, &p("norm_self"), d)?,
            self_q: mat(g, src, ops, &p("self_attn.q.weight"), &[d64, d64], d, d)?,
            self_q_b: vecw(g, src, ops, &p("self_attn.q.bias"), d)?,
            self_kv: stacked(g, src, ops, &[p("self_attn.k.weight"), p("self_attn.v.weight")], d)?,
            self_kv_b: cat_bias(g, src, ops, &[p("self_attn.k.bias"), p("self_attn.v.bias")], d)?,
            self_out: mat(g, src, ops, &p("self_attn.out.weight"), &[d64, d64], d, d)?,
            self_out_b: vecw(g, src, ops, &p("self_attn.out.bias"), d)?,
            norm_cross: norm(g, src, ops, &p("norm_cross"), d)?,
            cross_q: mat(g, src, ops, &p("cross_attn.q.weight"), &[d64, d64], d, d)?,
            cross_q_b: vecw(g, src, ops, &p("cross_attn.q.bias"), d)?,
            cross_kv: stacked(g, src, ops, &[p("cross_attn.k.weight"), p("cross_attn.v.weight")], d)?,
            cross_kv_b: cat_bias(g, src, ops, &[p("cross_attn.k.bias"), p("cross_attn.v.bias")], d)?,
            cross_out: mat(g, src, ops, &p("cross_attn.out.weight"), &[d64, d64], d, d)?,
            cross_out_b: vecw(g, src, ops, &p("cross_attn.out.bias"), d)?,
            norm_ff: norm(g, src, ops, &p("norm_ff"), d)?,
            ff_in,
            ff_in_b: vecw(g, src, ops, &p("ff.dense_in.bias"), d_ff)?,
            ff_out,
            ff_out_b: vecw(g, src, ops, &p("ff.dense_out.bias"), d)?,
        });
    }
    let eos = g.get_u64("tokenizer.ggml.eos_token_id")? as usize;
    let prompt = prompt(&vocab, "en")?;
    Ok(Cohere {
        mel,
        mel_filters,
        mel_window,
        encoder,
        proj,
        proj_b,
        d,
        heads,
        d_ff,
        max_seq,
        vocab_n,
        embed,
        embed_rows,
        pos,
        embed_norm: norm(g, src, ops, "dec.embed.norm", d)?,
        layers,
        final_norm: norm(g, src, ops, "dec.final_norm", d)?,
        head,
        head_b: vecw(g, src, ops, "head.bias", vocab_n)?,
        vocab,
        eos,
        prompt,
    })
}

/// The decoder's buffers, in the encoder plan's arena.
pub struct DecPlan {
    /// Encoder frames and decoder rows (prompt length) the buffers hold.
    pub cap_t: usize,
    pub cap_rows: usize,
    /// The projected encoder output [cap_t][d].
    pub enc: Buf,
    /// Per layer: cross-attention keys and values [cap_t][2d].
    pub cross: Vec<Buf>,
    /// Per layer: self-attention keys and values [max_seq][2d].
    pub selfkv: Vec<Buf>,
    pub x: Buf,
    pub h: Buf,
    pub q: Buf,
    pub att: Buf,
    pub ff: Buf,
    pub logits: Buf,
}

impl Cohere {
    /// Buffers for `cap_t` encoder frames and prompts up to `cap_rows`
    /// tokens, in `arena`.
    pub fn plan_decoder(&self, ops: &mut dyn Ops, arena: ArenaId, cap_t: usize, cap_rows: usize) -> Result<DecPlan, EngineError> {
        let d = self.d;
        let rows = cap_rows.max(1);
        let mut cross = Vec::with_capacity(self.layers.len());
        let mut selfkv = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            cross.push(ops.buffer(arena, cap_t * 2 * d)?);
            selfkv.push(ops.buffer(arena, self.max_seq * 2 * d)?);
        }
        Ok(DecPlan {
            cap_t,
            cap_rows: rows,
            enc: ops.buffer(arena, cap_t * d)?,
            cross,
            selfkv,
            x: ops.buffer(arena, rows * d)?,
            h: ops.buffer(arena, rows * d)?,
            q: ops.buffer(arena, rows * d)?,
            att: ops.buffer(arena, rows * d)?,
            ff: ops.buffer(arena, rows * self.d_ff)?,
            logits: ops.buffer(arena, self.vocab_n + 1)?,
        })
    }

    /// Queue the projection of the encoder output `enc_out` ([t][d_enc]) and
    /// every layer's cross-attention keys and values.
    pub fn queue_cross(&self, ops: &mut dyn Ops, plan: &DecPlan, enc_out: Buf, t: usize) {
        ops.matmul(enc_out, &self.proj, Some(&self.proj_b), plan.enc, t, Act::None, 0.0);
        for (l, c) in self.layers.iter().zip(plan.cross.iter()) {
            ops.matmul(plan.enc, &l.cross_kv, Some(&l.cross_kv_b), *c, t, Act::None, 0.0);
        }
    }

    /// `out[r] = E[tokens[r]] + P[p0 + r]`, before the embedding norm.
    pub fn embed(&self, tokens: &[usize], p0: usize, out: &mut [f32]) {
        let d = self.d;
        for (r, &tok) in tokens.iter().enumerate() {
            let o = &mut out[r * d..(r + 1) * d];
            self.embed_rows.row(tok.min(self.vocab_n - 1), o);
            let p = &self.pos[(p0 + r) * d..(p0 + r + 1) * d];
            for i in 0..d {
                o[i] += p[i];
            }
        }
    }

    /// Queue the decoder over `rows` tokens at positions `p0..`, whose
    /// embeddings (`embed`) are in `plan.h`, against `t` encoder frames,
    /// writing the last row's logits to `plan.logits`.
    pub fn queue_tokens(&self, ops: &mut dyn Ops, plan: &DecPlan, rows: usize, p0: usize, t: usize) {
        let d = self.d;
        let dk = d / self.heads;
        ops.layer_norm(plan.h, plan.x, rows, d, &self.embed_norm.gamma, &self.embed_norm.beta, EPS);
        for (li, l) in self.layers.iter().enumerate() {
            let kv = plan.selfkv[li];
            ops.layer_norm(plan.x, plan.h, rows, d, &l.norm_self.gamma, &l.norm_self.beta, EPS);
            ops.matmul(plan.h, &l.self_q, Some(&l.self_q_b), plan.q, rows, Act::None, 0.0);
            ops.matmul(plan.h, &l.self_kv, Some(&l.self_kv_b), kv.view(p0 * 2 * d), rows, Act::None, 0.0);
            ops.mha(plan.q, d, kv, kv.view(d), 2 * d, plan.att, rows, p0 + rows, self.heads, dk, Some(p0));
            ops.matmul(plan.att, &l.self_out, Some(&l.self_out_b), plan.x, rows, Act::None, 1.0);
            ops.layer_norm(plan.x, plan.h, rows, d, &l.norm_cross.gamma, &l.norm_cross.beta, EPS);
            ops.matmul(plan.h, &l.cross_q, Some(&l.cross_q_b), plan.q, rows, Act::None, 0.0);
            let c = plan.cross[li];
            ops.mha(plan.q, d, c, c.view(d), 2 * d, plan.att, rows, t, self.heads, dk, None);
            ops.matmul(plan.att, &l.cross_out, Some(&l.cross_out_b), plan.x, rows, Act::None, 1.0);
            ops.layer_norm(plan.x, plan.h, rows, d, &l.norm_ff.gamma, &l.norm_ff.beta, EPS);
            ops.matmul(plan.h, &l.ff_in, Some(&l.ff_in_b), plan.ff, rows, Act::Relu, 0.0);
            ops.matmul(plan.ff, &l.ff_out, Some(&l.ff_out_b), plan.x, rows, Act::None, 1.0);
        }
        let last = plan.x.view((rows - 1) * d);
        ops.layer_norm(last, plan.h, 1, d, &self.final_norm.gamma, &self.final_norm.beta, EPS);
        ops.matmul(plan.h, &self.head, Some(&self.head_b), plan.logits, 1, Act::None, 0.0);
    }

    /// Greedy decoding against the `t` encoder frames whose cross-attention
    /// keys and values `queue_cross` queued: `prompt` in one pass, then a
    /// token per step until the end token or `max_seq` positions. `step`
    /// reads the logits after each pass and returns the next token (the
    /// first highest logit); `host` is scratch for embeddings. Returns the
    /// tokens after the prompt, without the end token.
    pub fn greedy(&self, ops: &mut dyn Ops, plan: &DecPlan, prompt: &[usize], t: usize, logits: &mut Vec<f32>, host: &mut Vec<f32>) -> Result<Vec<usize>, EngineError> {
        let d = self.d;
        let p = prompt.len();
        if p == 0 || p > plan.cap_rows || p >= self.max_seq {
            return Err(EngineError::Failed(String::from("prompt does not fit the decoder plan")));
        }
        logits.resize(self.vocab_n, 0.0);
        host.resize(p * d, 0.0);
        self.embed(prompt, 0, &mut host[..p * d]);
        ops.upload(plan.h, &host[..p * d])?;
        self.queue_tokens(ops, plan, p, 0, t);
        let mut out: Vec<usize> = Vec::new();
        loop {
            let tok = ops.argmax(plan.logits, self.vocab_n)?;
            if tok == self.eos {
                break;
            }
            out.push(tok);
            let pos = p + out.len() - 1;
            if pos >= self.max_seq {
                break;
            }
            self.embed(&[tok], pos, &mut host[..d]);
            ops.upload(plan.h, &host[..d])?;
            self.queue_tokens(ops, plan, 1, pos, t);
        }
        Ok(out)
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detokenizes_bytes_and_specials() {
        let v: Vec<String> = ["<|en|>", "\u{2581}Hello", ",", "\u{2581}w", "orld", "<0xC3>", "<0xA9>", "<pad>"].iter().map(|s| s.to_string()).collect();
        assert_eq!(detokenize(&v, &[0, 1, 2, 3, 4, 5, 6, 7]), "Hello, world\u{e9}");
    }

    #[test]
    fn argmax_takes_the_first() {
        assert_eq!(crate::ops::argmax(&[1.0, 3.0, 3.0, f32::NAN]), 1);
    }
}
