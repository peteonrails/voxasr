//! NVIDIA Canary-1B-v2 (`general.architecture = canary`): a 32-layer
//! FastConformer encoder (`conformer.rs`, 8x subsampling, biases enabled,
//! 1024 hidden) paired with an 8-layer pre-LN Transformer decoder (ReLU,
//! 1024 hidden, 8 heads, fixed sinusoidal positional encodings, tied
//! embeddings/head) decoded greedily with a KV cache.
//!
//! Supports all 25 European languages of Canary-1B-v2 for both ASR
//! (`source_lang == target_lang`) and speech translation
//! (`source_lang != target_lang`), with configurable punctuation/casing
//! (`<|pnc|>` / `<|nopnc|>`), ITN (`<|itn|>` / `<|noitn|>`), timestamps, and
//! diarization prompt tokens.
//!
//! Decoder forward pass:
//! ```text
//! x = LN_embed(E[token] + P[position])            P: fixed sinusoidal table
//! per layer: x += SelfAttn(LN x)                  causal, K/V cached
//!            x += CrossAttn(LN x, enc)            enc: encoder output (or projected)
//!            x += W2 relu(W1 LN x)
//! logits = LN_final(x) . E^T + b                  head tied to E
//! ```

use crate::cohere::{detokenize as sp_detokenize, token_id, DecLayer, DecPlan, HostRows};
use crate::conformer::{Encoder, Norm};
use crate::gguf::{Gguf, TensorSource};
use crate::load::{self, host, key_usize, mat, mat_from, norm, vecw, EncoderShape};
use crate::mel::MelConfig;
use crate::ops::{Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};

const EPS: f32 = 1e-5;

/// The 25 European languages supported by NVIDIA Canary-1B-v2 (ISO 639-1).
pub const LANGUAGES: &[&str] = &[
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt",
    "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
];

/// Prompt configuration for Canary-1B-v2 decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptOptions {
    pub source_lang: String,
    pub target_lang: String,
    pub pnc: bool,
    pub itn: bool,
    pub timestamps: bool,
    pub diarize: bool,
}

impl Default for PromptOptions {
    fn default() -> Self {
        Self {
            source_lang: String::from("en"),
            target_lang: String::from("en"),
            pnc: true,
            itn: false,
            timestamps: false,
            diarize: false,
        }
    }
}

impl PromptOptions {
    /// ASR (same source and target language) with punctuation & casing on.
    pub fn asr(lang: &str) -> Self {
        Self {
            source_lang: lang.to_ascii_lowercase(),
            target_lang: lang.to_ascii_lowercase(),
            ..Self::default()
        }
    }

    /// Speech translation from `source_lang` to `target_lang` with punctuation on.
    pub fn translate(source_lang: &str, target_lang: &str) -> Self {
        Self {
            source_lang: source_lang.to_ascii_lowercase(),
            target_lang: target_lang.to_ascii_lowercase(),
            ..Self::default()
        }
    }
}

/// Special prompt token IDs stored in the GGUF metadata (or looked up in vocab).
#[derive(Clone, Debug)]
pub struct SpecialTokens {
    pub startofcontext: usize,
    pub startoftranscript: usize,
    pub emo_undefined: usize,
    pub pnc: usize,
    pub nopnc: usize,
    pub itn: usize,
    pub noitn: usize,
    pub timestamp: usize,
    pub notimestamp: usize,
    pub diarize: usize,
    pub nodiarize: usize,
}

pub struct Canary {
    pub mel: MelConfig,
    /// Exact NeMo mel filterbank `[n_mels][n_bins]` and Hann window when present.
    pub mel_filters: Option<Vec<f32>>,
    pub mel_window: Option<Vec<f32>>,
    pub encoder: Encoder,
    /// Optional encoder-to-decoder linear projection `[d][d_enc]` (absent in
    /// Canary-1B-v2 where `d_enc == d == 1024`).
    pub proj: Option<(Weight, Weight)>,
    pub d: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub max_seq: usize,
    pub vocab_n: usize,
    /// Token embeddings `[vocab][d]`, also used as the tied output head.
    pub embed: Weight,
    pub embed_rows: HostRows,
    /// Fixed positional encodings `[max_seq][d]`.
    pub pos: Vec<f32>,
    pub embed_norm: Norm,
    pub layers: Vec<DecLayer>,
    pub final_norm: Norm,
    pub head: Weight,
    pub head_b: Weight,
    pub vocab: Vec<String>,
    pub languages: Vec<String>,
    pub specials: SpecialTokens,
    pub eos: usize,
    /// Default decoder prompt (`en -> en`, punctuation on).
    pub prompt: Vec<usize>,
}

/// Text from Canary token IDs: special tokens (`<|...|>`, `<unk>`, `<pad>`)
/// dropped, byte tokens (`<0xHH>`) decoded, SentencePiece U+2581 as space.
pub fn detokenize(vocab: &[String], tokens: &[usize]) -> String {
    sp_detokenize(vocab, tokens)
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

fn special_id(g: &Gguf, vocab: &[String], key: &str, piece: &str) -> Result<usize, String> {
    if let Ok(v) = g.get_u64(key) {
        return Ok(v as usize);
    }
    token_id(vocab, piece).ok_or_else(|| format!("missing special token {} ({})", piece, key))
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Canary, String> {
    if g.get_str("general.architecture")? != "canary" {
        return Err(String::from("not a canary model"));
    }
    let k = |s: &str| key_usize(g, &format!("stt.canary.{}", s));
    if k("encoder.subsampling_factor")? != 8 {
        return Err(String::from("canary: only 8x subsampling is supported"));
    }
    if g.get_str("stt.canary.decoder.activation")? != "relu" {
        return Err(String::from("canary: only a relu decoder is supported"));
    }
    if g.get_str("stt.frontend.normalize")? != "per_feature" || g.get_str("stt.frontend.window")? != "hann" {
        return Err(String::from("canary: unsupported frontend settings"));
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
        use_bias: g.get_bool("stt.canary.encoder.use_bias")?,
    };
    let n_bins = (mel.n_fft / 2 + 1) as u64;
    let mel_filters = if g.find("frontend.mel_filterbank").is_ok() {
        Some(host(g, src, "frontend.mel_filterbank", &[n_bins, n_mels as u64])?)
    } else {
        None
    };
    let mel_window = if g.find("frontend.window").is_ok() {
        Some(host(g, src, "frontend.window", &[mel.win_length as u64])?)
    } else {
        None
    };
    let encoder = load::encoder(g, src, ops, &shape)?;
    let d_enc = shape.d;
    let d = k("decoder.hidden_size")?;
    let heads = k("decoder.n_heads")?;
    let d_ff = k("decoder.inner_size")?;
    let n_layers = k("decoder.n_layers")?;
    let max_seq = k("decoder.max_seq_len")?;
    if heads == 0 || d % heads != 0 {
        return Err(String::from("canary: bad decoder hyperparameters"));
    }
    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    let vocab_n = vocab.len();
    let (d64, v64) = (d as u64, vocab_n as u64);

    let proj = if g.find("enc_dec_proj.weight").is_ok() {
        let w = mat(g, src, ops, "enc_dec_proj.weight", &[d_enc as u64, d64], d, d_enc)?;
        let b = vecw(g, src, ops, "enc_dec_proj.bias", d)?;
        Some((w, b))
    } else {
        if d_enc != d {
            return Err(format!("canary: encoder d_model ({}) != decoder hidden_size ({}) without enc_dec_proj", d_enc, d));
        }
        None
    };

    let embed = mat(g, src, ops, "dec.embed.token.weight", &[d64, v64], vocab_n, d)?;
    let embed_rows = HostRows::from_gguf(g, src, "dec.embed.token.weight", vocab_n, d)?;
    let head = if g.get_bool("stt.canary.head.tied_weights")? {
        embed
    } else {
        mat(g, src, ops, "head.weight", &[d64, v64], vocab_n, d)?
    };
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

    let eos = special_id(g, &vocab, "tokenizer.ggml.eos_token_id", "<|endoftext|>")?;
    let specials = SpecialTokens {
        startofcontext: special_id(g, &vocab, "stt.canary.prompt.startofcontext_id", "<|startofcontext|>")?,
        startoftranscript: special_id(g, &vocab, "stt.canary.prompt.startoftranscript_id", "<|startoftranscript|>")?,
        emo_undefined: special_id(g, &vocab, "stt.canary.prompt.emo_undefined_id", "<|emo:undefined|>")?,
        pnc: special_id(g, &vocab, "stt.canary.prompt.pnc_id", "<|pnc|>")?,
        nopnc: special_id(g, &vocab, "stt.canary.prompt.nopnc_id", "<|nopnc|>")?,
        itn: special_id(g, &vocab, "stt.canary.prompt.itn_id", "<|itn|>")?,
        noitn: special_id(g, &vocab, "stt.canary.prompt.noitn_id", "<|noitn|>")?,
        timestamp: special_id(g, &vocab, "stt.canary.prompt.timestamp_id", "<|timestamp|>")?,
        notimestamp: special_id(g, &vocab, "stt.canary.prompt.notimestamp_id", "<|notimestamp|>")?,
        diarize: special_id(g, &vocab, "stt.canary.prompt.diarize_id", "<|diarize|>")?,
        nodiarize: special_id(g, &vocab, "stt.canary.prompt.nodiarize_id", "<|nodiarize|>")?,
    };
    let languages = g.get_strings("stt.canary.languages").unwrap_or_else(|_| LANGUAGES.iter().map(|s| s.to_string()).collect());
    let def_src = g.get_str("stt.canary.prompt.default_source_lang").unwrap_or("en");
    let def_tgt = g.get_str("stt.canary.prompt.default_target_lang").unwrap_or("en");

    let mut canary = Canary {
        mel,
        mel_filters,
        mel_window,
        encoder,
        proj,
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
        languages,
        specials,
        eos,
        prompt: Vec::new(),
    };
    canary.prompt = canary.build_prompt(&PromptOptions::translate(def_src, def_tgt))?;
    Ok(canary)
}

/// Build the 9-token Canary v2 prompt from `vocab`, `specials`, and `opts`.
pub fn build_prompt_tokens(vocab: &[String], specials: &SpecialTokens, opts: &PromptOptions) -> Result<Vec<usize>, String> {
    let src_tok = format!("<|{}|>", opts.source_lang.to_ascii_lowercase());
    let tgt_tok = format!("<|{}|>", opts.target_lang.to_ascii_lowercase());
    let src_id = token_id(vocab, &src_tok).ok_or_else(|| format!("canary: unsupported source language '{}'", opts.source_lang))?;
    let tgt_id = token_id(vocab, &tgt_tok).ok_or_else(|| format!("canary: unsupported target language '{}'", opts.target_lang))?;
    Ok(vec![
        specials.startofcontext,
        specials.startoftranscript,
        specials.emo_undefined,
        src_id,
        tgt_id,
        if opts.pnc { specials.pnc } else { specials.nopnc },
        if opts.itn { specials.itn } else { specials.noitn },
        if opts.timestamps { specials.timestamp } else { specials.notimestamp },
        if opts.diarize { specials.diarize } else { specials.nodiarize },
    ])
}

/// Parse a CLI / `Session::set_language` language spec:
/// - `None`, `""`, or `"auto"` -> default prompt (`en -> en`, `pnc = true`)
/// - `"de"` -> ASR in German (`de -> de`)
/// - `"en->de"` or `"en:de"` -> speech translation from English to German
pub fn parse_language_spec(spec: Option<&str>) -> PromptOptions {
    let Some(s) = spec.map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")) else {
        return PromptOptions::default();
    };
    if let Some((src, tgt)) = s.split_once("->").or_else(|| s.split_once(':')) {
        PromptOptions::translate(src.trim(), tgt.trim())
    } else {
        PromptOptions::asr(s)
    }
}

impl Canary {
    /// Build a decoder prompt for the given options.
    pub fn build_prompt(&self, opts: &PromptOptions) -> Result<Vec<usize>, String> {
        build_prompt_tokens(&self.vocab, &self.specials, opts)
    }

    /// Build a decoder prompt from a language spec (`"en"`, `"fr"`, `"en->de"`,
    /// `"de:en"`, or `None`/`"auto"` for the model's default prompt).
    pub fn prompt_for(&self, spec: Option<&str>) -> Result<Vec<usize>, String> {
        let Some(s) = spec.map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")) else {
            return Ok(self.prompt.clone());
        };
        let opts = parse_language_spec(Some(s));
        self.build_prompt(&opts)
    }

    /// Buffers for `cap_t` encoder frames and prompts up to `cap_rows` tokens,
    /// in `arena`.
    pub fn plan_decoder(&self, ops: &mut dyn Ops, arena: ArenaId, cap_t: usize, cap_rows: usize) -> Result<DecPlan, EngineError> {
        let d = self.d;
        let rows = cap_rows.max(1);
        let mut cross = Vec::with_capacity(self.layers.len());
        let mut selfkv = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            cross.push(ops.buffer(arena, cap_t * 2 * d)?);
            selfkv.push(ops.buffer(arena, self.max_seq * 2 * d)?);
        }
        // Only allocate a full projected-encoder buffer if an enc_dec_proj exists.
        let enc_len = if self.proj.is_some() { cap_t * d } else { 1 };
        Ok(DecPlan {
            cap_t,
            cap_rows: rows,
            enc: ops.buffer(arena, enc_len)?,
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

    /// Queue optional encoder projection and every decoder layer's
    /// cross-attention K/V projections.
    pub fn queue_cross(&self, ops: &mut dyn Ops, plan: &DecPlan, enc_out: Buf, t: usize) {
        let enc_in = match &self.proj {
            Some((w, b)) => {
                ops.matmul(enc_out, w, Some(b), plan.enc, t, Act::None, 0.0);
                plan.enc
            }
            None => enc_out,
        };
        for (l, c) in self.layers.iter().zip(plan.cross.iter()) {
            ops.matmul(enc_in, &l.cross_kv, Some(&l.cross_kv_b), *c, t, Act::None, 0.0);
        }
    }

    /// `out[r] = E[tokens[r]] + P[p0 + r]`, before `embed_norm`.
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

    /// Queue the decoder over `rows` tokens at positions `p0..` whose
    /// embeddings are in `plan.h`, against `t` encoder frames, writing the
    /// last row's logits to `plan.logits`.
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

    /// Greedy autoregressive decoding from `prompt` against `t` encoder frames
    /// prepared by `queue_cross`, stopping at `<|endoftext|>` or `max_seq`.
    pub fn greedy(&self, ops: &mut dyn Ops, plan: &DecPlan, prompt: &[usize], t: usize, logits: &mut Vec<f32>, host: &mut Vec<f32>) -> Result<Vec<usize>, EngineError> {
        let d = self.d;
        let p = prompt.len();
        if p == 0 || p > plan.cap_rows || p >= self.max_seq {
            return Err(EngineError::Failed(String::from("canary: prompt does not fit the decoder plan")));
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

    fn test_vocab() -> (Vec<String>, SpecialTokens) {
        let mut v: Vec<String> = vec![
            "<unk>",
            "<|nospeech|>",
            "<pad>",
            "<|endoftext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|nopnc|>",
            "<|startofcontext|>",
            "<|itn|>",
            "<|noitn|>",
            "<|timestamp|>",
            "<|notimestamp|>",
            "<|diarize|>",
            "<|nodiarize|>",
            "<|emo:undefined|>",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        for &lang in LANGUAGES {
            v.push(format!("<|{}|>", lang));
        }
        let specials = SpecialTokens {
            startofcontext: 7,
            startoftranscript: 4,
            emo_undefined: 14,
            pnc: 5,
            nopnc: 6,
            itn: 8,
            noitn: 9,
            timestamp: 10,
            notimestamp: 11,
            diarize: 12,
            nodiarize: 13,
        };
        (v, specials)
    }

    #[test]
    fn prompt_supports_all_25_languages_and_translation() {
        let (v, sp) = test_vocab();
        assert_eq!(LANGUAGES.len(), 25);
        for &lang in LANGUAGES {
            let p = build_prompt_tokens(&v, &sp, &PromptOptions::asr(lang)).unwrap();
            assert_eq!(p.len(), 9);
            assert_eq!(p[0], sp.startofcontext);
            assert_eq!(p[1], sp.startoftranscript);
            assert_eq!(p[2], sp.emo_undefined);
            assert_eq!(p[3], p[4]);
            assert_eq!(p[5], sp.pnc);
            assert_eq!(p[6], sp.noitn);
            assert_eq!(p[7], sp.notimestamp);
            assert_eq!(p[8], sp.nodiarize);
        }
        let tr = build_prompt_tokens(&v, &sp, &PromptOptions::translate("en", "de")).unwrap();
        assert_ne!(tr[3], tr[4]);
        assert_eq!(v[tr[3]], "<|en|>");
        assert_eq!(v[tr[4]], "<|de|>");

        let no_pnc = build_prompt_tokens(
            &v,
            &sp,
            &PromptOptions { pnc: false, itn: true, ..PromptOptions::asr("fr") },
        )
        .unwrap();
        assert_eq!(no_pnc[5], sp.nopnc);
        assert_eq!(no_pnc[6], sp.itn);

        assert!(build_prompt_tokens(&v, &sp, &PromptOptions::asr("zz")).is_err());
    }

    #[test]
    fn parse_language_spec_handles_asr_and_translation() {
        assert_eq!(parse_language_spec(None), PromptOptions::default());
        assert_eq!(parse_language_spec(Some("auto")), PromptOptions::default());
        assert_eq!(parse_language_spec(Some("de")), PromptOptions::asr("de"));
        assert_eq!(parse_language_spec(Some("en->fr")), PromptOptions::translate("en", "fr"));
        assert_eq!(parse_language_spec(Some("es:en")), PromptOptions::translate("es", "en"));
    }

    #[test]
    fn real_model_transcribes_when_env_set() {
        let Ok(gguf_path) = std::env::var("VOXASR_TEST_CANARY_GGUF") else {
            return;
        };
        let Ok(wav_path) = std::env::var("VOXASR_TEST_WAV") else {
            return;
        };
        let src = crate::gguf::FileSource::open(&gguf_path).expect("open canary gguf");
        let g = crate::gguf::read_header(&src).expect("read canary gguf header");
        let par: std::sync::Arc<dyn crate::par::Parallel> = std::sync::Arc::new(crate::par::Scoped(4));
        let mut loader = crate::cpu::CpuLoader::new(par.clone());
        let model = load(&g, &src, &mut loader).expect("load canary");
        let mut ops = crate::cpu::CpuOps::new(loader.finish(), &crate::kernels::PORTABLE, par.clone());
        let mut frontend = crate::mel::Frontend::new(MelConfig {
            sample_rate: model.mel.sample_rate,
            n_fft: model.mel.n_fft,
            win_length: model.mel.win_length,
            hop: model.mel.hop,
            n_mels: model.mel.n_mels,
            f_min: model.mel.f_min,
            f_max: model.mel.f_max,
            preemph: model.mel.preemph,
            normalize: model.mel.normalize,
        })
        .expect("frontend");
        frontend.pad_frame = true;
        frontend.set_tables(model.mel_filters.as_deref(), model.mel_window.as_deref()).expect("set_tables");

        let wav_bytes = std::fs::read(&wav_path).expect("read wav");
        let samples = crate::wav::parse(&wav_bytes).expect("parse wav");
        let n_mel = frontend.n_frames(samples.len());
        let mut mel = vec![0.0f32; n_mel * model.mel.n_mels];
        frontend.compute(&samples, &mut mel, par.as_ref());

        let plan = model.encoder.plan(&mut ops, n_mel).expect("plan encoder");
        let t = crate::conformer::encoder_len(n_mel);
        let mut pos_table = vec![0.0f32; (2 * t - 1) * model.encoder.d_model];
        crate::conformer::rel_positions(t, model.encoder.d_model, &mut pos_table);
        ops.write(plan.pos_in, &pos_table).expect("write pos");
        let dec = model.plan_decoder(&mut ops, plan.arena, t, model.prompt.len()).expect("plan decoder");
        ops.upload(plan.mel, &mel).expect("upload mel");
        let (t_out, enc_out) = model.encoder.run(&mut ops, &plan, plan.pos_in, n_mel);
        model.queue_cross(&mut ops, &dec, enc_out, t_out);
        ops.flush().expect("flush");
        let mut logits = Vec::new();
        let mut host = Vec::new();
        let tokens = model.greedy(&mut ops, &dec, &model.prompt, t_out, &mut logits, &mut host).expect("greedy");
        let text = detokenize(&model.vocab, &tokens);
        assert!(!text.is_empty(), "expected non-empty canary transcript");
    }
}
