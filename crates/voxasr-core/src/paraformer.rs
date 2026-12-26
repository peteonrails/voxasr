//! Paraformer (Alibaba FunASR / Sherpa-ONNX) non-autoregressive ASR model:
//! Kaldi fbank frontend with LFR (7 frames, stride 6) and CMVN, sinusoidal
//! positional encoding, a 50-layer SAN-M encoder, a CIF (Continuous
//! Integrate-and-Fire) acoustic embedding predictor, and a 16+1-layer
//! bidirectional SAN-M decoder with cross-attention and greedy argmax.
//!
//! Written against [`Ops`] and [`WeightSink`] so it runs on both CPU SIMD
//! and Vulkan GPU backends.

use crate::gguf::{Gguf, TensorSource};
use crate::load::{host, key_usize, mat, vecw};
use crate::ops::{Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};
use crate::sensevoice::{KaldiFbank, Layer, Norm};

/// One SAN-M decoder layer (`decoders.i`): FFN (with inner LayerNorm, no
/// residual yet) -> norm2 -> FSMN depthwise conv (+ identity) -> residual ->
/// norm3 -> multi-head cross-attention over encoder output -> residual.
pub struct DecoderLayer {
    pub norm1: Norm,
    pub fc1: Weight,
    pub fc1_b: Weight,
    pub ffn_norm: Norm,
    pub fc2: Weight,
    pub norm2: Norm,
    /// FSMN depthwise kernel `[d][k]`, with its identity residual folded into
    /// the centre tap.
    pub fsmn: Weight,
    pub norm3: Norm,
    pub q: Weight,
    pub q_b: Weight,
    pub kv: Weight,
    pub kv_b: Weight,
    pub out: Weight,
    pub out_b: Weight,
}

/// Final FFN-only decoder layer (`decoders3.0`), without residual.
pub struct DecoderFinalLayer {
    pub norm1: Norm,
    pub fc1: Weight,
    pub fc1_b: Weight,
    pub ffn_norm: Norm,
    pub fc2: Weight,
}

pub struct Paraformer {
    pub frontend: KaldiFbank,
    pub d_model: usize,
    pub enc_heads: usize,
    pub enc_d_ff: usize,
    pub enc_kernel: usize,
    pub dec_heads: usize,
    pub dec_d_ff: usize,
    pub dec_kernel: usize,
    pub eps: f32,
    pub cif_threshold: f32,
    pub cif_tail_threshold: f32,
    pub enc_layers: Vec<Layer>,
    pub enc_after_norm: Norm,
    pub cif_conv_w: Weight,
    pub cif_conv_b: Weight,
    pub cif_out_w: Weight,
    pub cif_out_b: Weight,
    pub dec_layers: Vec<DecoderLayer>,
    pub dec_final: DecoderFinalLayer,
    pub dec_after_norm: Norm,
    pub output_w: Weight,
    pub output_b: Weight,
    pub vocab: Vec<String>,
    pub blank: usize,
    pub bos: usize,
    pub eos: usize,
    pub unk: usize,
}

pub struct Plan {
    pub arena: ArenaId,
    /// Capacity in LFR frames (also bounds CIF token count L <= T).
    pub cap: usize,
    pub x: Buf,
    pub cur: Buf,
    pub enc: Buf,
    pub h: Buf,
    pub qkv: Buf,
    pub att: Buf,
    pub v: Buf,
    pub fs: Buf,
    pub big: Buf,
    pub big_norm: Buf,
    pub cif_col: Buf,
    pub alphas: Buf,
    pub dec_x: Buf,
    pub dec_tmp: Buf,
    pub q: Buf,
    pub kv: Buf,
    pub logits: Buf,
    pub best: Buf,
}

/// Output of host-side CIF integration.
pub struct CifOutput {
    /// Acoustic embeddings `[n_tokens][d_model]`.
    pub embeds: Vec<f32>,
    /// Encoder frame index where each token fired.
    pub fire_frames: Vec<usize>,
}

impl Paraformer {
    pub fn plan(&self, ops: &mut dyn Ops, cap: usize) -> Result<Plan, EngineError> {
        let d = self.d_model;
        let dim = self.frontend.dim();
        let d_ff = self.enc_d_ff.max(self.dec_d_ff);
        let a = ops.arena_create();
        let plan = (|| -> Result<Plan, EngineError> {
            Ok(Plan {
                arena: a,
                cap,
                x: ops.buffer(a, cap * dim)?,
                cur: ops.buffer(a, cap * d)?,
                enc: ops.buffer(a, cap * d)?,
                h: ops.buffer(a, cap * dim.max(d))?,
                qkv: ops.buffer(a, cap * 3 * d)?,
                att: ops.buffer(a, cap * d)?,
                v: ops.buffer(a, cap * d)?,
                fs: ops.buffer(a, cap * d)?,
                big: ops.buffer(a, cap * d_ff)?,
                big_norm: ops.buffer(a, cap * self.dec_d_ff)?,
                cif_col: ops.buffer(a, cap * 3 * d)?,
                alphas: ops.buffer(a, cap)?,
                dec_x: ops.buffer(a, cap * d)?,
                dec_tmp: ops.buffer(a, cap * d)?,
                q: ops.buffer(a, cap * d)?,
                kv: ops.buffer(a, cap * 2 * d)?,
                logits: ops.buffer(a, cap * self.vocab.len())?,
                best: ops.buffer(a, 2 * cap)?,
            })
        })();
        if plan.is_err() {
            ops.arena_free(a);
        }
        plan
    }

    /// Scale LFR features (`[n][dim]`) by `sqrt(d_model)` and add sinusoidal
    /// positions `1..=n` (sines in `0..dim/2`, cosines in `dim/2..dim`).
    pub fn input(&self, feats: &[f32], n: usize, out: &mut Vec<f32>) {
        let dim = self.frontend.dim();
        out.clear();
        out.resize(n * dim, 0.0);
        let scale = (self.d_model as f32).sqrt();
        let half = dim / 2;
        let inc = (10000.0f32).ln() / (half as f32 - 1.0);
        let inv: Vec<f32> = (0..half).map(|i| (-(i as f32) * inc).exp()).collect();
        for r in 0..n {
            let p = (r + 1) as f32;
            let row = r * dim;
            for i in 0..half {
                let a = p * inv[i];
                out[row + i] = feats[row + i] * scale + a.sin();
                out[row + half + i] = feats[row + half + i] * scale + a.cos();
            }
        }
    }

    fn enc_layer(&self, ops: &mut dyn Ops, plan: &Plan, l: &Layer, x: Buf, out: Buf, t: usize) {
        let (d, eps) = (self.d_model, self.eps);
        let dk = d / self.enc_heads;
        ops.layer_norm(x, plan.h, t, l.d_in, &l.norm1.gamma, &l.norm1.beta, eps);
        ops.matmul(plan.h, &l.qkv, Some(&l.qkv_b), plan.qkv, t, Act::None, 0.0);
        ops.attention(plan.qkv, plan.att, t, self.enc_heads, dk, None);
        ops.copy_cols(plan.qkv.view(2 * d), plan.v, t, d, 3 * d, d, 0);
        if l.d_in == d {
            ops.dwconv1d(plan.v, plan.fs, t, d, &l.fsmn, None, (self.enc_kernel - 1) / 2);
            ops.matmul(plan.att, &l.out, Some(&l.out_b), plan.fs, t, Act::None, 1.0);
            ops.add_to(plan.fs, x, t * d);
        } else {
            ops.dwconv1d(plan.v, out, t, d, &l.fsmn, None, (self.enc_kernel - 1) / 2);
            ops.matmul(plan.att, &l.out, Some(&l.out_b), out, t, Act::None, 1.0);
        }
        let cur = if l.d_in == d { x } else { out };
        ops.layer_norm(cur, plan.h, t, d, &l.norm2.gamma, &l.norm2.beta, eps);
        ops.matmul(plan.h, &l.fc1, Some(&l.fc1_b), plan.big, t, Act::Relu, 0.0);
        ops.matmul(plan.big, &l.fc2, Some(&l.fc2_b), cur, t, Act::None, 1.0);
    }

    /// Queue the 50-layer SAN-M encoder and the CIF alpha predictor over the
    /// `t` LFR frames in `plan.x`. Results land in `plan.enc` (`[t][d]`) and
    /// `plan.alphas` (`[t]`).
    pub fn run_encoder_and_cif(&self, ops: &mut dyn Ops, plan: &Plan, t: usize) {
        let d = self.d_model;
        for (i, l) in self.enc_layers.iter().enumerate() {
            if i == 0 {
                self.enc_layer(ops, plan, l, plan.x, plan.cur, t);
            } else {
                self.enc_layer(ops, plan, l, plan.cur, plan.cur, t);
            }
        }
        ops.layer_norm(plan.cur, plan.enc, t, d, &self.enc_after_norm.gamma, &self.enc_after_norm.beta, self.eps);
        // CIF predictor: Conv1d(k=3, pad=1) -> ReLU -> Linear(d -> 1) -> Sigmoid.
        ops.im2col_k3(plan.enc, plan.cif_col, t, d, 1);
        ops.matmul(plan.cif_col, &self.cif_conv_w, Some(&self.cif_conv_b), plan.h, t, Act::Relu, 0.0);
        ops.matmul(plan.h, &self.cif_out_w, Some(&self.cif_out_b), plan.alphas, t, Act::Sigmoid, 0.0);
    }

    /// Host-side CIF integrate-and-fire (`CifPredictorV2::cif_wo_hidden`).
    /// Takes encoder output `enc` (`[t][d]`) and predicted `alphas` (`[t]`),
    /// appends the zero tail frame with `cif_tail_threshold`, and returns the
    /// fired acoustic embeddings `[L][d]` and their firing frame indices.
    pub fn cif_integrate(&self, enc: &[f32], alphas: &[f32], t: usize) -> CifOutput {
        let d = self.d_model;
        let mut total = self.cif_tail_threshold;
        for i in 0..t {
            total += alphas[i];
        }
        let expected = total.floor() as usize;
        if expected == 0 {
            return CifOutput { embeds: Vec::new(), fire_frames: Vec::new() };
        }
        let mut embeds = Vec::with_capacity(expected * d);
        let mut fire_frames = Vec::with_capacity(expected);
        let mut frame = vec![0.0f32; d];
        let mut integrate = 0.0f32;
        for i in 0..=t {
            let alpha = if i < t { alphas[i] } else { self.cif_tail_threshold };
            let dist_comp = 1.0 - integrate;
            let integrate_next = integrate + alpha;
            if integrate_next >= self.cif_threshold {
                let cur = dist_comp;
                let remainds = alpha - cur;
                if i < t {
                    let row = &enc[i * d..(i + 1) * d];
                    for c in 0..d {
                        frame[c] += cur * row[c];
                    }
                }
                embeds.extend_from_slice(&frame);
                fire_frames.push(i.min(t.saturating_sub(1)));
                if i < t {
                    let row = &enc[i * d..(i + 1) * d];
                    for c in 0..d {
                        frame[c] = remainds * row[c];
                    }
                } else {
                    for c in 0..d {
                        frame[c] = 0.0;
                    }
                }
                integrate = integrate_next - 1.0;
            } else {
                if i < t {
                    let row = &enc[i * d..(i + 1) * d];
                    for c in 0..d {
                        frame[c] += alpha * row[c];
                    }
                }
                integrate = integrate_next;
            }
        }
        CifOutput { embeds, fire_frames }
    }

    /// Queue the 16+1-layer SAN-M decoder, output projection, and greedy
    /// per-token argmax over `l` acoustic embeddings already uploaded to
    /// `plan.dec_x`, attending to `t` encoder frames in `plan.enc`.
    /// Argmax results land in `plan.best` (`[2 * l]`).
    pub fn run_decoder(&self, ops: &mut dyn Ops, plan: &Plan, t: usize, l: usize) {
        let (d, eps) = (self.d_model, self.eps);
        let dk = d / self.dec_heads;
        let fsmn_left = (self.dec_kernel - 1) / 2;
        for dl in &self.dec_layers {
            // 1. FFN (pre-norm, inner LayerNorm, no bias on fc2, no residual yet).
            ops.layer_norm(plan.dec_x, plan.h, l, d, &dl.norm1.gamma, &dl.norm1.beta, eps);
            ops.matmul(plan.h, &dl.fc1, Some(&dl.fc1_b), plan.big, l, Act::Relu, 0.0);
            ops.layer_norm(plan.big, plan.big_norm, l, self.dec_d_ff, &dl.ffn_norm.gamma, &dl.ffn_norm.beta, eps);
            ops.matmul(plan.big_norm, &dl.fc2, None, plan.h, l, Act::None, 0.0);
            // 2. FSMN self-attention (+ identity folded into kernel) + residual from dec_x.
            ops.layer_norm(plan.h, plan.dec_tmp, l, d, &dl.norm2.gamma, &dl.norm2.beta, eps);
            ops.dwconv1d(plan.dec_tmp, plan.fs, l, d, &dl.fsmn, None, fsmn_left);
            ops.add_to(plan.fs, plan.dec_x, l * d);
            // 3. Cross-attention over encoder output + residual.
            ops.layer_norm(plan.dec_x, plan.h, l, d, &dl.norm3.gamma, &dl.norm3.beta, eps);
            ops.matmul(plan.h, &dl.q, Some(&dl.q_b), plan.q, l, Act::None, 0.0);
            ops.matmul(plan.enc, &dl.kv, Some(&dl.kv_b), plan.kv, t, Act::None, 0.0);
            ops.mha(plan.q, d, plan.kv, plan.kv.view(d), 2 * d, plan.att, l, t, self.dec_heads, dk, None);
            ops.matmul(plan.att, &dl.out, Some(&dl.out_b), plan.dec_x, l, Act::None, 1.0);
        }
        // Final FFN-only layer (decoders3.0), no residual.
        let df = &self.dec_final;
        ops.layer_norm(plan.dec_x, plan.h, l, d, &df.norm1.gamma, &df.norm1.beta, eps);
        ops.matmul(plan.h, &df.fc1, Some(&df.fc1_b), plan.big, l, Act::Relu, 0.0);
        ops.layer_norm(plan.big, plan.big_norm, l, self.dec_d_ff, &df.ffn_norm.gamma, &df.ffn_norm.beta, eps);
        ops.matmul(plan.big_norm, &df.fc2, None, plan.h, l, Act::None, 0.0);
        // Output norm, linear projection, greedy argmax.
        ops.layer_norm(plan.h, plan.dec_tmp, l, d, &self.dec_after_norm.gamma, &self.dec_after_norm.beta, eps);
        ops.matmul(plan.dec_tmp, &self.output_w, Some(&self.output_b), plan.logits, l, Act::None, 0.0);
        ops.argmax_rows(plan.logits, plan.best, l, self.vocab.len());
    }
}

fn is_latin_token(s: &str) -> bool {
    s.chars().next().map(|c| c.is_ascii_alphanumeric() || c == '\'').unwrap_or(false)
}

fn is_special_token(s: &str) -> bool {
    s.len() >= 2 && s.starts_with('<') && s.ends_with('>')
}

/// Detokenize Paraformer token ids into text: skips special tokens
/// (`<blank>`, `<s>`, `</s>`, `<unk>`, `<OOV>`, `<gbg>`), merges `@@`-suffixed
/// BPE subwords without spaces, and inserts spaces between Latin words while
/// keeping CJK characters adjacent.
pub fn detokenize(vocab: &[String], tokens: &[usize], blank: usize, bos: usize, eos: usize, unk: usize) -> String {
    let mut out = String::new();
    let mut prev_bpe_cont = false;
    let mut prev_latin = false;
    for &id in tokens {
        if id == blank || id == bos || id == eos || id == unk {
            continue;
        }
        let Some(tok) = vocab.get(id) else {
            continue;
        };
        if tok.is_empty() || is_special_token(tok) {
            continue;
        }
        let (piece, bpe_cont) = match tok.strip_suffix("@@") {
            Some(p) => (p, true),
            None => (tok.as_str(), false),
        };
        let latin = is_latin_token(piece);
        if !out.is_empty() && !prev_bpe_cont && (latin && prev_latin) {
            out.push(' ');
        }
        out.push_str(piece);
        prev_bpe_cont = bpe_cont;
        prev_latin = latin;
    }
    out
}

fn norm(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, prefix: &str, d: usize) -> Result<Norm, String> {
    let n = crate::load::norm(g, src, ops, prefix, d)?;
    Ok(Norm { gamma: n.gamma, beta: n.beta })
}

fn enc_layer(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, p: &str, d_in: usize, d: usize, d_ff: usize, k: usize) -> Result<Layer, String> {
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

fn dec_layer(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, p: &str, d: usize, d_ff: usize, k: usize) -> Result<DecoderLayer, String> {
    let n = |s: &str| format!("{}.{}", p, s);
    let (d64, f64_) = (d as u64, d_ff as u64);
    let mut fsmn = host(g, src, &n("attn.fsmn.weight"), &[k as u64, 1, d64])?;
    let centre = (k - 1) / 2;
    for c in 0..d {
        fsmn[c * k + centre] += 1.0;
    }
    Ok(DecoderLayer {
        norm1: norm(g, src, ops, &n("norm1"), d)?,
        fc1: mat(g, src, ops, &n("ffn.fc1.weight"), &[d64, f64_], d_ff, d)?,
        fc1_b: vecw(g, src, ops, &n("ffn.fc1.bias"), d_ff)?,
        ffn_norm: norm(g, src, ops, &n("ffn.norm"), d_ff)?,
        fc2: mat(g, src, ops, &n("ffn.fc2.weight"), &[f64_, d64], d, d_ff)?,
        norm2: norm(g, src, ops, &n("norm2"), d)?,
        fsmn: ops.weight_f32(&fsmn, d, k).map_err(|e| format!("{}: {}", n("attn.fsmn.weight"), e))?,
        norm3: norm(g, src, ops, &n("norm3"), d)?,
        q: mat(g, src, ops, &n("cross.q.weight"), &[d64, d64], d, d)?,
        q_b: vecw(g, src, ops, &n("cross.q.bias"), d)?,
        kv: mat(g, src, ops, &n("cross.kv.weight"), &[d64, 2 * d64], 2 * d, d)?,
        kv_b: vecw(g, src, ops, &n("cross.kv.bias"), 2 * d)?,
        out: mat(g, src, ops, &n("cross.out.weight"), &[d64, d64], d, d)?,
        out_b: vecw(g, src, ops, &n("cross.out.bias"), d)?,
    })
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Paraformer, String> {
    if g.get_str("general.architecture")? != "paraformer" {
        return Err(String::from("not a paraformer model"));
    }
    let key = |k: &str| key_usize(g, &format!("stt.paraformer.{}", k));
    let n_enc = key("encoder.n_blocks")?;
    let dim = key("encoder.d_input")?;
    let d = key("encoder.d_model")?;
    let enc_heads = key("encoder.n_heads")?;
    let enc_d_ff = key("encoder.d_ff")?;
    let enc_kernel = key("encoder.kernel_size")?;
    let n_dec = key("decoder.n_blocks")?;
    let n_dec_final = key("decoder.n_final_blocks")?;
    let dec_d = key("decoder.d_model")?;
    let dec_heads = key("decoder.n_heads")?;
    let dec_d_ff = key("decoder.d_ff")?;
    let dec_kernel = key("decoder.kernel_size")?;
    if dec_d != d || n_enc == 0 || n_dec == 0 || n_dec_final != 1 {
        return Err(String::from("unsupported Paraformer encoder/decoder dimensions"));
    }
    if enc_heads == 0 || d % enc_heads != 0 || dec_heads == 0 || d % dec_heads != 0 || enc_kernel % 2 != 1 || dec_kernel % 2 != 1 {
        return Err(String::from("bad Paraformer hyperparameters"));
    }
    let eps = g.get_f64("stt.paraformer.layer_norm_eps").unwrap_or(1e-12) as f32;
    let cif_threshold = g.get_f64("stt.paraformer.cif.threshold").unwrap_or(1.0) as f32;
    let cif_tail_threshold = g.get_f64("stt.paraformer.cif.tail_threshold").unwrap_or(0.45) as f32;

    if g.get_str("stt.frontend.type")? != "kaldi_fbank_lfr" || g.get_str("stt.frontend.window")? != "hamming" || !g.get_bool("stt.frontend.snip_edges")? || g.get_f64("stt.frontend.dither")? != 0.0 {
        return Err(String::from("unsupported Paraformer frontend settings"));
    }
    let n_mels = key_usize(g, "stt.frontend.num_mels")?;
    let (lfr_m, lfr_n) = (key_usize(g, "stt.frontend.lfr_m")?, key_usize(g, "stt.frontend.lfr_n")?);
    if n_mels * lfr_m != dim {
        return Err(String::from("stacked features do not match the encoder input"));
    }
    let shift = host(g, src, "frontend.cmvn.shift", &[dim as u64])?;
    let scale = host(g, src, "frontend.cmvn.scale", &[dim as u64])?;
    let frontend = KaldiFbank::new(
        key_usize(g, "stt.frontend.sample_rate")?,
        key_usize(g, "stt.frontend.win_length")?,
        key_usize(g, "stt.frontend.hop_length")?,
        n_mels,
        g.get_bool("stt.frontend.upscale_samples")?,
        lfr_m,
        lfr_n,
        shift,
        scale,
    )?;

    let mut enc_layers = Vec::with_capacity(n_enc);
    enc_layers.push(enc_layer(g, src, ops, "enc.encoders0.0", dim, d, enc_d_ff, enc_kernel)?);
    for i in 0..n_enc - 1 {
        enc_layers.push(enc_layer(g, src, ops, &format!("enc.encoders.{}", i), d, d, enc_d_ff, enc_kernel)?);
    }
    let enc_after_norm = norm(g, src, ops, "enc.after_norm", d)?;

    let d64 = d as u64;
    let cif_conv_w = mat(g, src, ops, "cif.conv.weight", &[3 * d64, d64], d, 3 * d)?;
    let cif_conv_b = vecw(g, src, ops, "cif.conv.bias", d)?;
    let cif_out_w = mat(g, src, ops, "cif.out.weight", &[d64, 1], 1, d)?;
    let cif_out_b = vecw(g, src, ops, "cif.out.bias", 1)?;

    let mut dec_layers = Vec::with_capacity(n_dec);
    for i in 0..n_dec {
        dec_layers.push(dec_layer(g, src, ops, &format!("dec.decoders.{}", i), d, dec_d_ff, dec_kernel)?);
    }
    let f64_ = dec_d_ff as u64;
    let dec_final = DecoderFinalLayer {
        norm1: norm(g, src, ops, "dec.decoders3.0.norm1", d)?,
        fc1: mat(g, src, ops, "dec.decoders3.0.ffn.fc1.weight", &[d64, f64_], dec_d_ff, d)?,
        fc1_b: vecw(g, src, ops, "dec.decoders3.0.ffn.fc1.bias", dec_d_ff)?,
        ffn_norm: norm(g, src, ops, "dec.decoders3.0.ffn.norm", dec_d_ff)?,
        fc2: mat(g, src, ops, "dec.decoders3.0.ffn.fc2.weight", &[f64_, d64], d, dec_d_ff)?,
    };
    let dec_after_norm = norm(g, src, ops, "dec.after_norm", d)?;

    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    let n_vocab = vocab.len();
    let output_w = mat(g, src, ops, "dec.output.weight", &[d64, n_vocab as u64], n_vocab, d)?;
    let output_b = vecw(g, src, ops, "dec.output.bias", n_vocab)?;

    let blank = key_usize(g, "tokenizer.ggml.blank_token_id").unwrap_or(0);
    let bos = key_usize(g, "tokenizer.ggml.bos_token_id").unwrap_or(1);
    let eos = key_usize(g, "tokenizer.ggml.eos_token_id").unwrap_or(2);
    let unk = key_usize(g, "tokenizer.ggml.unk_token_id").unwrap_or(n_vocab.saturating_sub(1));

    Ok(Paraformer {
        frontend,
        d_model: d,
        enc_heads,
        enc_d_ff,
        enc_kernel,
        dec_heads,
        dec_d_ff,
        dec_kernel,
        eps,
        cif_threshold,
        cif_tail_threshold,
        enc_layers,
        enc_after_norm,
        cif_conv_w,
        cif_conv_b,
        cif_out_w,
        cif_out_b,
        dec_layers,
        dec_final,
        dec_after_norm,
        output_w,
        output_b,
        vocab,
        blank,
        bos,
        eos,
        unk,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detokenize_merges_bpe_and_handles_cjk() {
        let vocab: Vec<String> = vec![
            "<blank>", "<s>", "</s>", "hello", "world", "de@@", "tec@@", "tion", "开", "放", "时", "间", "<unk>",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let en = detokenize(&vocab, &[1, 3, 4, 5, 6, 7, 2], 0, 1, 2, 12);
        assert_eq!(en, "hello world detection");
        let zh = detokenize(&vocab, &[8, 9, 10, 11, 2], 0, 1, 2, 12);
        assert_eq!(zh, "开放时间");
    }
}
