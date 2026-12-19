//! Parakeet TDT model definition: reads hyperparameters and tensors from the
//! GGUF, checks every shape against the hyperparameters, and builds the
//! shared conformer encoder plus the TDT head. Tensor names and shapes are
//! the GGUF file's own; the math is NeMo's (see conformer.rs, tdt.rs).

use crate::conformer::Encoder;
use crate::gguf::{Gguf, TensorSource};
use crate::load::{self, host, key_usize, mat, vecw};
use crate::mel::MelConfig;
use crate::ops::{Weight, WeightSink};
use crate::tdt::{Lstm, PackedF32, TdtHead};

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
        normalize: true,
    };
    if g.get_str("stt.frontend.normalize")? != "per_feature" || g.get_str("stt.frontend.window")? != "hann" {
        return Err(String::from("unsupported frontend settings"));
    }
    let d64 = d as u64;
    let encoder = load::encoder(g, src, ops, &load::EncoderShape { n_layers, d, heads, d_ff, kconv, channels: c, n_mels, att_window: DEFAULT_ATT_WINDOW, use_bias: false })?;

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
        let wx = host(g, src, &format!("pred.lstm.{}.Wx", l), &[h64, 4 * h64])?;
        let wh = host(g, src, &format!("pred.lstm.{}.Wh", l), &[h64, 4 * h64])?;
        let bias = host(g, src, &format!("pred.lstm.{}.bias", l), &[4 * h64])?;
        lstm.push(Lstm::new(&wx, &wh, bias, hidden, hidden, par));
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
        pred_w: if host_head { PackedF32::new_on(&host(g, src, "joint.pred.weight", &[h64, jh as u64])?, jh, hidden, par) } else { PackedF32::empty() },
        pred_b: if host_head { host(g, src, "joint.pred.bias", &[jh as u64])? } else { Vec::new() },
        out_w: if host_head { PackedF32::new_on(&host(g, src, "joint.out.weight", &[jh as u64, n_out])?, n_out as usize, jh, par) } else { PackedF32::empty() },
        out_b: host(g, src, "joint.out.bias", &[n_out])?,
    };
    let joint_enc_w = mat(g, src, ops, "joint.enc.weight", &[d64, jh as u64], jh, d)?;
    let joint_enc_b = vecw(g, src, ops, "joint.enc.bias", jh)?;
    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    if vocab.len() != vocab_n {
        return Err(String::from("vocabulary size does not match the predictor"));
    }
    Ok(Parakeet {
        encoder,
        joint_enc_w,
        joint_enc_b,
        head,
        mel,
        vocab,
    })
}

/// SentencePiece-style detokenization: U+2581 starts a word; special
/// tokens (`<...>`) are dropped. Works on bytes (U+2581 is E2 96 81).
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
