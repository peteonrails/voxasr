//! SenseVoice Small (Alibaba FunAudioLLM) model definition: a Kaldi-style
//! fbank frontend with low frame rate stacking (LFR, 7 frames every 6) and
//! CMVN from the file, four query rows (language, event, emotion, text
//! normalization) prepended, a SAN-M encoder (self-attention plus an FSMN
//! memory: a depthwise conv over the values), and a CTC head decoded
//! greedily. The query rows come out as tag tokens (`<|en|>` ...), which
//! detokenization drops.
//!
//! Math from SenseVoice's public reference implementation (MIT,
//! FunAudioLLM/SenseVoice `model.py`: `SenseVoiceEncoderSmall`,
//! `EncoderLayerSANM`, `MultiHeadedAttentionSANM`,
//! `SinusoidalPositionEncoder`, `SenseVoiceSmall.inference`), FunASR's
//! `WavFrontend` (MIT: `apply_lfr`, `apply_cmvn`, samples scaled by 2^15)
//! and torchaudio's `compliance.kaldi.fbank` (BSD-2-Clause: framing with
//! snip_edges, DC removal, pre-emphasis, the symmetric Hamming window,
//! padding to a power of two, Kaldi's mel banks); tensor names, shapes and
//! the `stt.sensevoice.*` keys from the GGUF file.

use crate::gguf::{Gguf, TensorSource};
use crate::gigaam::Dft;
use crate::load::{host, key_usize, mat, vecw};
use crate::ops::{Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};

/// Kaldi fbank (as torchaudio computes it) followed by LFR and CMVN.
pub struct KaldiFbank {
    pub sample_rate: usize,
    /// Samples per frame and between frames.
    pub win: usize,
    pub hop: usize,
    /// The window zero-padded to a power of two for the FFT.
    n_fft: usize,
    pub n_mels: usize,
    window: Vec<f64>,
    /// Kaldi mel banks over the first n_fft / 2 bins, [n_mels][n_fft / 2].
    banks: Vec<f64>,
    band_lo: Vec<usize>,
    band_hi: Vec<usize>,
    preemph: f64,
    upscale: bool,
    pub lfr_m: usize,
    pub lfr_n: usize,
    cmvn_shift: Vec<f32>,
    cmvn_scale: Vec<f32>,
    dft: Dft,
}

fn mel_scale(f: f64) -> f64 {
    1127.0 * (1.0 + f / 700.0).ln()
}

impl KaldiFbank {
    #[allow(clippy::too_many_arguments)]
    pub fn new(sample_rate: usize, win: usize, hop: usize, n_mels: usize, upscale: bool, lfr_m: usize, lfr_n: usize, cmvn_shift: Vec<f32>, cmvn_scale: Vec<f32>) -> Result<KaldiFbank, String> {
        if win < 2 || hop == 0 || n_mels < 4 || lfr_m == 0 || lfr_n == 0 || cmvn_shift.len() != n_mels * lfr_m || cmvn_scale.len() != cmvn_shift.len() {
            return Err(String::from("fbank: bad frontend settings"));
        }
        let mut n_fft = 1;
        while n_fft < win {
            n_fft *= 2;
        }
        // Symmetric Hamming (alpha 0.54, beta 0.46).
        let mut window = vec![0.0f64; win];
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / (win - 1) as f64).cos();
        }
        // Kaldi's mel banks: low 20 Hz, high the Nyquist frequency.
        let nyquist = sample_rate as f64 / 2.0;
        let (lo, hi) = (mel_scale(20.0), mel_scale(nyquist));
        let delta = (hi - lo) / (n_mels + 1) as f64;
        let half = n_fft / 2;
        let bin_width = sample_rate as f64 / n_fft as f64;
        let mut banks = vec![0.0f64; n_mels * half];
        let (mut band_lo, mut band_hi) = (vec![0usize; n_mels], vec![0usize; n_mels]);
        for m in 0..n_mels {
            let (left, center, right) = (lo + m as f64 * delta, lo + (m + 1) as f64 * delta, lo + (m + 2) as f64 * delta);
            let mut first = half;
            let mut last = 0;
            for b in 0..half {
                let mel = mel_scale(bin_width * b as f64);
                let up = (mel - left) / (center - left);
                let down = (right - mel) / (right - center);
                let v = up.min(down).max(0.0);
                banks[m * half + b] = v;
                if v != 0.0 {
                    first = first.min(b);
                    last = b + 1;
                }
            }
            band_lo[m] = first.min(last);
            band_hi[m] = last;
        }
        Ok(KaldiFbank { sample_rate, win, hop, n_fft, n_mels, window, banks, band_lo, band_hi, preemph: 0.97, upscale, lfr_m, lfr_n, cmvn_shift, cmvn_scale, dft: Dft::new(n_fft) })
    }

    /// Fbank frames for `n` samples (snip_edges: whole windows only).
    pub fn n_fbank(&self, n: usize) -> usize {
        if n < self.win {
            0
        } else {
            1 + (n - self.win) / self.hop
        }
    }

    /// LFR frames for `n` samples: ceil(fbank frames / lfr_n).
    pub fn n_frames(&self, n: usize) -> usize {
        self.n_fbank(n).div_ceil(self.lfr_n)
    }

    /// Feature width after stacking.
    pub fn dim(&self) -> usize {
        self.n_mels * self.lfr_m
    }

    /// LFR features as [n_frames][dim], after CMVN.
    pub fn compute(&self, audio: &[f32], out: &mut [f32], par: &dyn crate::par::Parallel) {
        let t = self.n_fbank(audio.len());
        let n_mels = self.n_mels;
        let mut fb = vec![0.0f32; t * n_mels];
        let scale = if self.upscale { 32768.0f64 } else { 1.0 };
        let (win, n_fft, half) = (self.win, self.n_fft, self.n_fft / 2);
        let eps = f32::EPSILON as f64;
        let frame = |first: usize, chunk: &mut [f32]| {
            let mut x = vec![0.0f64; n_fft];
            let mut re = vec![0.0f64; n_fft];
            let mut im = vec![0.0f64; n_fft];
            let mut power = vec![0.0f64; half + 1];
            for (r, row) in chunk.chunks_mut(n_mels).enumerate() {
                let s0 = (first + r) * self.hop;
                let mut mean = 0.0f64;
                for k in 0..win {
                    x[k] = audio[s0 + k] as f64 * scale;
                    mean += x[k];
                }
                mean /= win as f64;
                for v in x[..win].iter_mut() {
                    *v -= mean;
                }
                // Pre-emphasis; the first sample uses itself as its predecessor.
                for k in (1..win).rev() {
                    x[k] -= self.preemph * x[k - 1];
                }
                x[0] -= self.preemph * x[0];
                for k in 0..win {
                    x[k] *= self.window[k];
                }
                for v in x[win..].iter_mut() {
                    *v = 0.0;
                }
                self.dft.power(&x, &mut re, &mut im, &mut power);
                for m in 0..n_mels {
                    let mut acc = 0.0f64;
                    for b in self.band_lo[m]..self.band_hi[m] {
                        acc += self.banks[m * half + b] * power[b];
                    }
                    row[m] = acc.max(eps).ln() as f32;
                }
            }
        };
        let parts = par.threads().min(t / 8 + 1);
        crate::par::rows_mut(par, &mut fb, n_mels, t, parts, &frame);
        // LFR: frame i stacks fbank frames 6i - 3 .. 6i + 3, clamped to the
        // clip (the first frame repeated before it, the last after it).
        let (m, nn, dim) = (self.lfr_m, self.lfr_n, self.dim());
        let pad = (m - 1) / 2;
        for i in 0..self.n_frames(audio.len()) {
            for j in 0..m {
                let src = (i * nn + j).saturating_sub(pad).min(t.saturating_sub(1));
                for c in 0..n_mels {
                    let k = j * n_mels + c;
                    out[i * dim + k] = (fb[src * n_mels + c] + self.cmvn_shift[k]) * self.cmvn_scale[k];
                }
            }
        }
    }
}

pub struct Norm {
    pub gamma: Weight,
    pub beta: Weight,
}

/// One SAN-M encoder layer (pre-norm).
pub struct Layer {
    /// Input width (the first layer takes the stacked features).
    pub d_in: usize,
    pub norm1: Norm,
    pub qkv: Weight,
    pub qkv_b: Weight,
    pub out: Weight,
    pub out_b: Weight,
    /// The FSMN's depthwise kernel [d][k], with its identity residual folded
    /// into the centre tap.
    pub fsmn: Weight,
    pub norm2: Norm,
    pub fc1: Weight,
    pub fc1_b: Weight,
    pub fc2: Weight,
    pub fc2_b: Weight,
}

pub struct SenseVoice {
    pub frontend: KaldiFbank,
    pub d_model: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub kernel: usize,
    /// Query embeddings [16][dim]: rows are the special ids.
    pub embed: Vec<f32>,
    /// encoders0 + encoders, then `after_norm`, then tp_encoders, then `tp_norm`.
    pub layers: Vec<Layer>,
    pub tp_layers: Vec<Layer>,
    pub after_norm: Norm,
    pub tp_norm: Norm,
    pub ctc_w: Weight,
    pub ctc_b: Weight,
    pub vocab: Vec<String>,
    pub blank: usize,
    /// Language query ids by name ("auto", "zh", "en", ...).
    pub languages: Vec<(String, usize)>,
    pub event: usize,
    pub emotion: usize,
    pub with_itn: usize,
    pub without_itn: usize,
}

/// Number of query rows in front of the features.
pub const QUERIES: usize = 4;

pub struct Plan {
    pub arena: ArenaId,
    /// Capacity in LFR frames (queries not included).
    pub cap: usize,
    pub x: Buf,
    pub cur: Buf,
    pub other: Buf,
    pub h: Buf,
    pub qkv: Buf,
    pub att: Buf,
    pub v: Buf,
    pub fs: Buf,
    pub big: Buf,
    pub logits: Buf,
    pub best: Buf,
}

impl SenseVoice {
    pub fn plan(&self, ops: &mut dyn Ops, cap: usize) -> Result<Plan, EngineError> {
        let t = cap + QUERIES;
        let (d, dim) = (self.d_model, self.frontend.dim());
        let a = ops.arena_create();
        let plan = (|| -> Result<Plan, EngineError> {
            Ok(Plan {
                arena: a,
                cap,
                x: ops.buffer(a, t * dim)?,
                cur: ops.buffer(a, t * d)?,
                other: ops.buffer(a, t * d)?,
                h: ops.buffer(a, t * dim.max(d))?,
                qkv: ops.buffer(a, t * 3 * d)?,
                att: ops.buffer(a, t * d)?,
                v: ops.buffer(a, t * d)?,
                fs: ops.buffer(a, t * d)?,
                big: ops.buffer(a, t * self.d_ff)?,
                logits: ops.buffer(a, t * self.vocab.len())?,
                best: ops.buffer(a, 2 * t)?,
            })
        })();
        if plan.is_err() {
            ops.arena_free(a);
        }
        plan
    }

    /// The query id for `language` (`None`, "" or "auto": automatic).
    pub fn language(&self, language: Option<&str>) -> Result<usize, String> {
        let lang = language.filter(|l| !l.is_empty()).unwrap_or("auto");
        match self.languages.iter().find(|(k, _)| k == lang) {
            Some((_, i)) => Ok(*i),
            None => Err(format!("language '{}' is not supported by this model", lang)),
        }
    }

    /// The encoder input for `n` LFR frames already in `feats` ([n][dim]):
    /// the four query rows, then the frames, all scaled by sqrt(d_model),
    /// plus sinusoidal positions 1.. (sines then cosines over the width).
    pub fn input(&self, feats: &[f32], n: usize, lang: usize, itn: bool, out: &mut Vec<f32>) {
        let dim = self.frontend.dim();
        let t = n + QUERIES;
        out.clear();
        out.resize(t * dim, 0.0);
        let queries = [lang, self.event, self.emotion, if itn { self.with_itn } else { self.without_itn }];
        for (r, &q) in queries.iter().enumerate() {
            out[r * dim..(r + 1) * dim].copy_from_slice(&self.embed[q * dim..(q + 1) * dim]);
        }
        out[QUERIES * dim..t * dim].copy_from_slice(&feats[..n * dim]);
        let scale = (self.d_model as f32).sqrt();
        let half = dim / 2;
        let inc = (10000.0f32).ln() / (half as f32 - 1.0);
        let inv: Vec<f32> = (0..half).map(|i| (-(i as f32) * inc).exp()).collect();
        for r in 0..t {
            let p = (r + 1) as f32;
            for i in 0..half {
                let a = p * inv[i];
                out[r * dim + i] = out[r * dim + i] * scale + a.sin();
                out[r * dim + half + i] = out[r * dim + half + i] * scale + a.cos();
            }
        }
    }

    fn layer(&self, ops: &mut dyn Ops, plan: &Plan, l: &Layer, x: Buf, out: Buf, t: usize) {
        let (d, eps) = (self.d_model, 1e-5);
        let dk = d / self.heads;
        ops.layer_norm(x, plan.h, t, l.d_in, &l.norm1.gamma, &l.norm1.beta, eps);
        ops.matmul(plan.h, &l.qkv, Some(&l.qkv_b), plan.qkv, t, Act::None, 0.0);
        ops.attention(plan.qkv, plan.att, t, self.heads, dk, None);
        // FSMN memory: depthwise conv over v, plus v (folded into the kernel).
        ops.copy_cols(plan.qkv.view(2 * d), plan.v, t, d, 3 * d, d, 0);
        if l.d_in == d {
            ops.dwconv1d(plan.v, plan.fs, t, d, &l.fsmn, None, (self.kernel - 1) / 2);
            ops.matmul(plan.att, &l.out, Some(&l.out_b), plan.fs, t, Act::None, 1.0);
            ops.add_to(plan.fs, x, t * d);
        } else {
            // The first layer changes width: no residual around attention.
            ops.dwconv1d(plan.v, out, t, d, &l.fsmn, None, (self.kernel - 1) / 2);
            ops.matmul(plan.att, &l.out, Some(&l.out_b), out, t, Act::None, 1.0);
        }
        let cur = if l.d_in == d { x } else { out };
        ops.layer_norm(cur, plan.h, t, d, &l.norm2.gamma, &l.norm2.beta, eps);
        ops.matmul(plan.h, &l.fc1, Some(&l.fc1_b), plan.big, t, Act::Relu, 0.0);
        ops.matmul(plan.big, &l.fc2, Some(&l.fc2_b), cur, t, Act::None, 1.0);
    }

    /// Queue the encoder and the CTC head over the `t` rows (queries
    /// included) in `plan.x`, and the argmax of every frame into `plan.best`
    /// (`[2 t]`: index, 0).
    pub fn run(&self, ops: &mut dyn Ops, plan: &Plan, t: usize) {
        let d = self.d_model;
        let mut cur = plan.cur;
        for (i, l) in self.layers.iter().enumerate() {
            if i == 0 {
                self.layer(ops, plan, l, plan.x, plan.cur, t);
            } else {
                self.layer(ops, plan, l, cur, cur, t);
            }
        }
        ops.layer_norm(cur, plan.other, t, d, &self.after_norm.gamma, &self.after_norm.beta, 1e-5);
        cur = plan.other;
        for l in &self.tp_layers {
            self.layer(ops, plan, l, cur, cur, t);
        }
        ops.layer_norm(cur, plan.cur, t, d, &self.tp_norm.gamma, &self.tp_norm.beta, 1e-5);
        ops.matmul(plan.cur, &self.ctc_w, Some(&self.ctc_b), plan.logits, t, Act::None, 0.0);
        ops.argmax_rows(plan.logits, plan.best, t, self.vocab.len());
    }
}

/// Greedy CTC over each frame's best token (`best[2 f]`, as
/// `Ops::argmax_rows` writes it): repeats merged, blanks dropped. Returns
/// (token, first frame, frames) per emission.
pub fn ctc_collapse(best: &[f32], t: usize, blank: usize) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    let mut prev = usize::MAX;
    for f in 0..t {
        let tok = best[2 * f] as usize;
        if tok == prev {
            if let Some(last) = out.last_mut() {
                if last.0 == tok && last.1 + last.2 == f {
                    last.2 += 1;
                }
            }
            continue;
        }
        prev = tok;
        if tok != blank {
            out.push((tok, f, 1));
        }
    }
    out
}

fn norm(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, prefix: &str, d: usize) -> Result<Norm, String> {
    let n = crate::load::norm(g, src, ops, prefix, d)?;
    Ok(Norm { gamma: n.gamma, beta: n.beta })
}

fn layer(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, p: &str, d_in: usize, d: usize, d_ff: usize, k: usize) -> Result<Layer, String> {
    let n = |s: &str| format!("{}.{}", p, s);
    let (di, d64, f64_) = (d_in as u64, d as u64, d_ff as u64);
    let mut fsmn = host(g, src, &n("attn.fsmn.weight"), &[k as u64, 1, d64])?;
    let centre = (k - 1) / 2;
    for c in 0..d {
        fsmn[c * k + centre] += 1.0;
    }
    Ok(Layer {
        d_in,
        norm1: norm(g, src, ops, &n("norm_attn"), d_in)?,
        qkv: mat(g, src, ops, &n("attn.qkv.weight"), &[di, 3 * d64], 3 * d, d_in)?,
        qkv_b: vecw(g, src, ops, &n("attn.qkv.bias"), 3 * d)?,
        out: mat(g, src, ops, &n("attn.out.weight"), &[d64, d64], d, d)?,
        out_b: vecw(g, src, ops, &n("attn.out.bias"), d)?,
        fsmn: ops.weight_f32(&fsmn, d, k).map_err(|e| format!("{}: {}", n("attn.fsmn.weight"), e))?,
        norm2: norm(g, src, ops, &n("norm_ffn"), d)?,
        fc1: mat(g, src, ops, &n("ffn.fc1.weight"), &[d64, f64_], d_ff, d)?,
        fc1_b: vecw(g, src, ops, &n("ffn.fc1.bias"), d_ff)?,
        fc2: mat(g, src, ops, &n("ffn.fc2.weight"), &[f64_, d64], d, d_ff)?,
        fc2_b: vecw(g, src, ops, &n("ffn.fc2.bias"), d)?,
    })
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<SenseVoice, String> {
    if g.get_str("general.architecture")? != "sensevoice" {
        return Err(String::from("not a sensevoice model"));
    }
    let key = |k: &str| key_usize(g, &format!("stt.sensevoice.{}", k));
    let (n_blocks, tp_blocks, d, dim, heads, d_ff, kernel) = (key("encoder.n_blocks")?, key("encoder.tp_blocks")?, key("encoder.d_model")?, key("encoder.d_input")?, key("encoder.n_heads")?, key("encoder.d_ff")?, key("encoder.kernel_size")?);
    if g.get_str("stt.sensevoice.encoder.attention_type")? != "sanm" || key("encoder.sanm_shift")? != 0 || !g.get_bool("stt.sensevoice.encoder.normalize_before")? {
        return Err(String::from("only the pre-norm SAN-M encoder without shift is supported"));
    }
    if heads == 0 || d % heads != 0 || n_blocks == 0 || kernel % 2 != 1 {
        return Err(String::from("bad SenseVoice encoder hyperparameters"));
    }
    // Frontend.
    if g.get_str("stt.frontend.type")? != "kaldi_fbank_lfr" || g.get_str("stt.frontend.window")? != "hamming" || !g.get_bool("stt.frontend.snip_edges")? || g.get_f64("stt.frontend.dither")? != 0.0 {
        return Err(String::from("unsupported SenseVoice frontend settings"));
    }
    let n_mels = key_usize(g, "stt.frontend.num_mels")?;
    let (lfr_m, lfr_n) = (key_usize(g, "stt.frontend.lfr_m")?, key_usize(g, "stt.frontend.lfr_n")?);
    if n_mels * lfr_m != dim {
        return Err(String::from("stacked features do not match the encoder input"));
    }
    let shift = host(g, src, "frontend.cmvn.shift", &[dim as u64])?;
    let scale = host(g, src, "frontend.cmvn.scale", &[dim as u64])?;
    let frontend = KaldiFbank::new(key_usize(g, "stt.frontend.sample_rate")?, key_usize(g, "stt.frontend.win_length")?, key_usize(g, "stt.frontend.hop_length")?, n_mels, g.get_bool("stt.frontend.upscale_samples")?, lfr_m, lfr_n, shift, scale)?;
    let embed = host(g, src, "enc.embed.weight", &[dim as u64, 16])?;
    let mut layers = Vec::with_capacity(n_blocks);
    layers.push(layer(g, src, ops, "enc.encoders0.0", dim, d, d_ff, kernel)?);
    for i in 0..n_blocks - 1 {
        layers.push(layer(g, src, ops, &format!("enc.encoders.{}", i), d, d, d_ff, kernel)?);
    }
    let mut tp_layers = Vec::with_capacity(tp_blocks);
    for i in 0..tp_blocks {
        tp_layers.push(layer(g, src, ops, &format!("enc.tp_encoders.{}", i), d, d, d_ff, kernel)?);
    }
    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    let n_vocab = vocab.len();
    let mut languages = Vec::new();
    for (name, k) in [("auto", "lang_auto"), ("zh", "lang_zh"), ("en", "lang_en"), ("yue", "lang_yue"), ("ja", "lang_ja"), ("ko", "lang_ko"), ("nospeech", "lang_nospeech")] {
        if let Ok(i) = key(&format!("special.{}", k)) {
            languages.push((name.to_string(), i));
        }
    }
    let sv = SenseVoice {
        frontend,
        d_model: d,
        heads,
        d_ff,
        kernel,
        embed,
        layers,
        tp_layers,
        after_norm: norm(g, src, ops, "enc.after_norm", d)?,
        tp_norm: norm(g, src, ops, "enc.tp_norm", d)?,
        ctc_w: mat(g, src, ops, "ctc.head.weight", &[d as u64, n_vocab as u64], n_vocab, d)?,
        ctc_b: vecw(g, src, ops, "ctc.head.bias", n_vocab)?,
        blank: key_usize(g, "tokenizer.ggml.blank_token_id")?,
        languages,
        event: key("special.event_speech")?,
        emotion: key("special.emotion_neutral")?,
        with_itn: key("special.withitn")?,
        without_itn: key("special.woitn")?,
        vocab,
    };
    if [sv.event, sv.emotion, sv.with_itn, sv.without_itn].iter().chain(sv.languages.iter().map(|(_, i)| i)).any(|&i| i >= 16) {
        return Err(String::from("query id out of range"));
    }
    Ok(sv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_collapse_merges_repeats_and_drops_blanks() {
        let best: Vec<f32> = [5, 5, 0, 5, 7, 7, 0, 0, 7].iter().flat_map(|&t| [t as f32, 0.0]).collect();
        assert_eq!(ctc_collapse(&best, 9, 0), vec![(5, 0, 2), (5, 3, 1), (7, 4, 2), (7, 8, 1)]);
    }
}
