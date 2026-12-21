//! Parakeet TDT model definition: reads hyperparameters and tensors from the
//! GGUF, checks every shape against the hyperparameters, and builds the
//! shared conformer encoder plus the TDT head. Tensor names and shapes are
//! the GGUF file's own; the math is NeMo's (see conformer.rs, tdt.rs).

use crate::conformer::Encoder;
use crate::gguf::{self, Gguf, TensorSource};
use crate::load::{self, host, host_f16, host_q8, key_usize, mat, vecw};
use crate::mel::MelConfig;
use crate::ops::{Weight, WeightSink};
use crate::tdt::{Emission, HeadDims, Lstm, Packed, TdtHead};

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
    /// Parakeet Ultra's VAD head and long-audio segmenter, when present.
    pub seg: Option<crate::segment::Segmenter>,
    /// The language prompt of prompt-conditioned models (Nemotron ASR).
    pub prompt: Option<Prompt>,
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

/// Greedy RNN-T symbols per frame when the file names none (NeMo's and
/// GigaAM's default, `max_symbols = 10`).
pub const DEFAULT_MAX_SYMBOLS: usize = 10;

/// NeMo's language prompt (`EncDecRNNTBPEModelWithPrompt`): the encoder
/// output, with a one-hot prompt vector appended to every frame, goes
/// through Linear, ReLU, Linear before the joint. The one-hot's columns of
/// the first Linear are folded into one bias per prompt at load.
pub struct Prompt {
    /// The first Linear's encoder columns, [hidden][d].
    pub up_w: Weight,
    /// The first Linear's bias plus prompt i's column, per prompt index.
    pub up_b: Vec<Weight>,
    pub down_w: Weight,
    pub down_b: Weight,
    pub hidden: usize,
    /// Language names and their prompt indices, from the file.
    pub dictionary: Vec<(String, usize)>,
    /// The language-agnostic prompt.
    pub auto: usize,
}

impl Prompt {
    /// The prompt index for `language`, by NeMo's rules
    /// (`resolve_prompt_language`): `None` or "auto" is the
    /// language-agnostic prompt; an exact name (`de-DE`, `de`) is used as
    /// is; a bare code matches a `code-REGION` name only when exactly one does.
    pub fn index(&self, language: Option<&str>) -> Result<usize, String> {
        let Some(lang) = language else { return Ok(self.auto) };
        if let Some((_, i)) = self.dictionary.iter().find(|(k, _)| k == lang) {
            return Ok(*i);
        }
        let prefix = format!("{}-", lang.to_lowercase());
        let matches: Vec<&(String, usize)> = self.dictionary.iter().filter(|(k, _)| k.to_lowercase().starts_with(&prefix)).collect();
        match matches.len() {
            1 => Ok(matches[0].1),
            0 => Err(format!("language '{}' is not supported by this model", lang)),
            _ => Err(format!("language '{}' is ambiguous for this model", lang)),
        }
    }
}

/// Load the model's weights into `ops`. `host_head` also loads the TDT
/// head's weights as F32 on the host, for decoding on the CPU.
pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, host_head: bool) -> Result<Parakeet, String> {
    load_on(g, src, ops, host_head, &crate::par::Serial)
}

/// The transducer head (prediction network, joint) with the sizes `dims`:
/// TDT when `durations` is not empty, else a plain RNN-T (one duration of
/// 0, so a blank moves one frame on and a token stays). Without `host_head`
/// only the output bias is read (a GPU decodes).
pub fn load_head(g: &Gguf, src: &dyn TensorSource, dims: &HeadDims, durations: Vec<usize>, max_symbols: usize, host_head: bool, par: &dyn crate::par::Parallel) -> Result<TdtHead, String> {
    let (hidden, vocab_n, jh, n_extra) = (dims.hidden, dims.vocab, dims.joint_hidden, dims.extra);
    if durations.len() != n_extra || dims.blank >= vocab_n || max_symbols == 0 || dims.layers == 0 {
        return Err(String::from("bad transducer hyperparameters"));
    }
    let durations = if durations.is_empty() { vec![0] } else { durations };
    let h64 = hidden as u64;
    let mut lstm: Vec<Lstm> = Vec::new();
    let mut l = 0;
    while host_head && l < dims.layers {
        let (nx, nh) = (format!("pred.lstm.{}.Wx", l), format!("pred.lstm.{}.Wh", l));
        let bias = host(g, src, &format!("pred.lstm.{}.bias", l), &[4 * h64])?;
        let wdims = [h64, 4 * h64];
        let f16 = (host_f16(g, src, &nx, &wdims)?, host_f16(g, src, &nh, &wdims)?);
        let q8 = (host_q8(g, src, &nx, &wdims)?, host_q8(g, src, &nh, &wdims)?);
        match (f16, q8) {
            ((Some(wx), Some(wh)), _) => lstm.push(Lstm::new_f16(&wx, &wh, bias, hidden, hidden, par)),
            (_, (Some(wx), Some(wh))) => lstm.push(Lstm::new_q8(&wx, &wh, bias, hidden, hidden, par)),
            _ => {
                let wx = host(g, src, &nx, &wdims)?;
                let wh = host(g, src, &nh, &wdims)?;
                lstm.push(Lstm::new(&wx, &wh, bias, hidden, hidden, par));
            }
        }
        l += 1;
    }
    let n_out = (vocab_n + n_extra) as u64;
    Ok(TdtHead {
        hidden,
        joint_hidden: jh,
        vocab: vocab_n,
        blank: dims.blank,
        durations,
        max_symbols,
        embed: if host_head { host(g, src, "pred.embed.weight", &[h64, vocab_n as u64])? } else { Vec::new() },
        lstm,
        pred_w: if host_head { host_mat(g, src, "joint.pred.weight", jh, hidden, par)? } else { Packed::empty() },
        pred_b: if host_head { host(g, src, "joint.pred.bias", &[jh as u64])? } else { Vec::new() },
        out_w: if host_head { host_mat(g, src, "joint.out.weight", n_out as usize, jh, par)? } else { Packed::empty() },
        out_b: host(g, src, "joint.out.bias", &[n_out])?,
    })
}

/// The head's sizes under the `stt.parakeet.*` keys.
pub fn head_dims(g: &Gguf) -> Result<HeadDims, String> {
    Ok(HeadDims {
        hidden: key_usize(g, "stt.parakeet.predictor.hidden")?,
        layers: key_usize(g, "stt.parakeet.predictor.n_layers")?,
        vocab: key_usize(g, "stt.parakeet.predictor.vocab")?,
        joint_hidden: key_usize(g, "stt.parakeet.joint.hidden")?,
        extra: key_usize(g, "stt.parakeet.joint.num_extra_outputs")?,
        blank: key_usize(g, "tokenizer.ggml.blank_token_id")?,
    })
}

/// The language prompt's weights (`prompt.mlp.{0,2}`), if the file has one.
fn load_prompt(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, d: usize) -> Result<Option<Prompt>, String> {
    if g.find("prompt.mlp.0.weight").is_err() {
        return Ok(None);
    }
    let n = key_usize(g, "stt.parakeet.prompt.num_prompts")?;
    let hidden = key_usize(g, "stt.parakeet.prompt.hidden")?;
    if g.get_str("stt.parakeet.prompt.activation")? != "relu" {
        return Err(String::from("only a relu prompt kernel is supported"));
    }
    let k = d + n;
    let ui = g.expect("prompt.mlp.0.weight", &[k as u64, hidden as u64])?;
    let full = gguf::to_f32(g, src, ui)?;
    // The encoder columns keep the file's type when they are whole Q8_0 blocks.
    let up_w = if g.tensors[ui].dtype == gguf::TYPE_Q8_0 && d % 32 == 0 && n % 32 == 0 {
        let bytes = g.tensor_vec(src, ui)?;
        let (row, keep) = (k / 32 * 34, d / 32 * 34);
        let mut enc: Vec<u8> = Vec::with_capacity(hidden * keep);
        for r in 0..hidden {
            enc.extend_from_slice(&bytes[r * row..r * row + keep]);
        }
        ops.weight_q8_0(&[&enc], hidden, d).map_err(|e| format!("prompt.mlp.0.weight: {}", e))?
    } else {
        let mut enc = vec![0.0f32; hidden * d];
        for r in 0..hidden {
            enc[r * d..(r + 1) * d].copy_from_slice(&full[r * k..r * k + d]);
        }
        ops.weight_f32(&enc, hidden, d).map_err(|e| format!("prompt.mlp.0.weight: {}", e))?
    };
    // The one-hot input as a Q8_0 product sees it: quantized per block of 32
    // (scale 1/127 kept as binary16, value 127), so it weighs its column by
    // 127 * f16(1/127) rather than 1. Other weight types see 1.
    let one = if g.tensors[ui].dtype == gguf::TYPE_Q8_0 { 127.0 * crate::kernels::f16_to_f32(crate::kernels::f32_to_f16(1.0 / 127.0)) } else { 1.0 };
    let b = host(g, src, "prompt.mlp.0.bias", &[hidden as u64])?;
    let mut up_b = Vec::with_capacity(n);
    for i in 0..n {
        let mut bi = b.clone();
        for r in 0..hidden {
            bi[r] += full[r * k + d + i] * one;
        }
        up_b.push(ops.weight_f32(&bi, 1, hidden).map_err(|e| format!("prompt bias: {}", e))?);
    }
    let down_w = mat(g, src, ops, "prompt.mlp.2.weight", &[hidden as u64, d as u64], d, hidden)?;
    let down_b = vecw(g, src, ops, "prompt.mlp.2.bias", d)?;
    let names = g.get_strings("stt.parakeet.prompt.dictionary.locales")?;
    let idx = g.get_ints("stt.parakeet.prompt.dictionary.indices")?;
    if names.len() != idx.len() {
        return Err(String::from("bad prompt dictionary"));
    }
    let mut dictionary = Vec::with_capacity(names.len());
    for (name, &i) in names.into_iter().zip(idx.iter()) {
        if i < 0 || i as usize >= n {
            return Err(String::from("prompt index out of range"));
        }
        dictionary.push((name, i as usize));
    }
    let auto = key_usize(g, "stt.parakeet.prompt.auto_id")?;
    if auto >= n {
        return Err(String::from("prompt auto_id out of range"));
    }
    Ok(Some(Prompt { up_w, up_b, down_w, down_b, hidden, dictionary, auto }))
}

/// As `load`, packing the host head's matrices on `par`.
pub fn load_on(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, host_head: bool, par: &dyn crate::par::Parallel) -> Result<Parakeet, String> {
    if g.get_str("general.architecture")? != "parakeet" {
        return Err(String::from("not a parakeet model"));
    }
    let tdt = match g.get_str("stt.parakeet.head_kind")? {
        "tdt" => true,
        "rnnt" => false,
        k => return Err(format!("unsupported head '{}'", k)),
    };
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
    let (left, right) = (g.get_i64("stt.parakeet.encoder.att_context_left")?, g.get_i64("stt.parakeet.encoder.att_context_right")?);
    let mut variant = load::EncoderVariant::default();
    if left != -1 || right != -1 {
        // A cache-aware streaming model run offline: NeMo's forward masks
        // attention to chunks of right + 1 frames with left / (right + 1)
        // chunks of left context (`chunked_limited`).
        let style = g.get_str("stt.parakeet.encoder.att_context_style").unwrap_or("regular");
        if style != "chunked_limited" || left < 0 || right < 0 || left % (right + 1) != 0 {
            return Err(format!("attention context {} [{}, {}] is not supported", style, left, right));
        }
        variant.chunked = Some(((right + 1) as usize, (left / (right + 1)) as usize));
    }
    match g.get_str("stt.parakeet.encoder.conv_norm_type")? {
        "batch_norm" => {}
        "layer_norm" => variant.conv_layer_norm = true,
        t => return Err(format!("conv norm '{}' is not supported", t)),
    }
    if let (Ok(cl), Ok(cr)) = (g.get_i64("stt.parakeet.encoder.conv_context_left"), g.get_i64("stt.parakeet.encoder.conv_context_right")) {
        if cl < 0 || cr < 0 || (cl + cr + 1) as usize != kconv {
            return Err(String::from("bad conv context"));
        }
        variant.conv_left = Some(cl as usize);
    }
    if heads == 0 || d % heads != 0 || kconv % 2 != 1 {
        return Err(String::from("bad encoder hyperparameters"));
    }
    let normalize = match g.get_str("stt.frontend.normalize")? {
        "per_feature" => true,
        "none" => false,
        _ => return Err(String::from("unsupported frontend normalization")),
    };
    let mel = MelConfig {
        sample_rate: key_usize(g, "stt.frontend.sample_rate")?,
        n_fft: key_usize(g, "stt.frontend.n_fft")?,
        win_length: key_usize(g, "stt.frontend.win_length")?,
        hop: key_usize(g, "stt.frontend.hop_length")?,
        n_mels,
        f_min: g.get_f64("stt.frontend.f_min")?,
        f_max: g.get_f64("stt.frontend.f_max")?,
        preemph: g.get_f64("stt.frontend.pre_emphasis")? as f32,
        normalize,
    };
    if g.get_str("stt.frontend.window")? != "hann" {
        return Err(String::from("unsupported frontend settings"));
    }
    let d64 = d as u64;
    // A model that segments long audio itself sees at most one segment at a
    // time and attends over all of it (measured, see segment.rs).
    let seg = crate::segment::load(g, src, d)?;
    let att_window = if seg.is_some() { 0 } else { DEFAULT_ATT_WINDOW };
    let shape = load::EncoderShape { n_layers, d, heads, d_ff, kconv, channels: c, n_mels, att_window, use_bias: false };
    let encoder = load::encoder_with(g, src, ops, &shape, &variant)?;

    // Transducer head.
    let dims = head_dims(g)?;
    if g.get_str("stt.parakeet.joint.activation")? != "relu" {
        return Err(String::from("only a relu joint is supported"));
    }
    let (durations, max_symbols) = if tdt {
        let mut durations: Vec<usize> = Vec::new();
        for &x in &g.get_ints("stt.parakeet.tdt.durations")? {
            if x < 0 {
                return Err(String::from("negative TDT duration"));
            }
            durations.push(x as usize);
        }
        (durations, key_usize(g, "stt.parakeet.tdt.max_symbols")?)
    } else {
        if dims.extra != 0 {
            return Err(String::from("an RNN-T head with extra outputs"));
        }
        (Vec::new(), DEFAULT_MAX_SYMBOLS)
    };
    let head = load_head(g, src, &dims, durations, max_symbols, host_head, par)?;
    let jh = dims.joint_hidden;
    let joint_enc_w = mat(g, src, ops, "joint.enc.weight", &[d64, jh as u64], jh, d)?;
    let joint_enc_b = vecw(g, src, ops, "joint.enc.bias", jh)?;
    let prompt = load_prompt(g, src, ops, d)?;
    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    if vocab.len() != dims.vocab {
        return Err(String::from("vocabulary size does not match the predictor"));
    }
    Ok(Parakeet {
        encoder,
        joint_enc_w,
        joint_enc_b,
        head,
        mel,
        vocab,
        seg,
        prompt,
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
    // A dropped special token (Nemotron's `<en-US>` language tags) between
    // two word starts leaves one space, not two: transcribe.cpp 0.5.2 shows
    // ". This" for the pieces ".", "\u{2581}", "<en-US>", "\u{2581}This".
    let mut after_special = false;
    for &t in tokens {
        if t >= vocab.len() {
            continue;
        }
        let b = vocab[t].as_bytes();
        if b.len() >= 2 && b[0] == b'<' && b[b.len() - 1] == b'>' {
            after_special = true;
            continue;
        }
        let mut i = 0;
        if after_special && b.len() >= 3 && b[0] == 0xe2 && b[1] == 0x96 && b[2] == 0x81 && out.last() == Some(&b' ') {
            i = 3;
        }
        after_special = false;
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
        // A dropped special token between two word starts leaves one space.
        let tagged: Vec<String> = ["\u{2581}a", ".", "\u{2581}", "<en-US>", "\u{2581}B", "<de-DE>", "c"].iter().map(|s| s.to_string()).collect();
        assert_eq!(detokenize(&tagged, &[0, 1, 2, 3, 4, 5, 6]), "a. Bc");
        // A first token without U+2581 still starts a word.
        let w = words(&vocab, &[e(2, 0, 1), e(1, 1, 1)], (80, 1));
        assert_eq!(w, vec![Word { text: String::from("lo"), t0_ms: 0, t1_ms: 80 }, Word { text: String::from("Hel"), t0_ms: 80, t1_ms: 160 }]);
    }
}
