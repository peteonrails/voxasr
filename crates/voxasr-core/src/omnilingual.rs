//! Omnilingual ASR (Meta / fairseq2 wav2vec 2.0 CTC) model definition:
//! raw 16 kHz mono waveform (mean-variance normalized per clip) through a
//! 7-layer 1-D convolutional feature extractor (Conv1D + LayerNorm + GELU),
//! post-extract LayerNorm and linear projection to `d_model`, a grouped
//! 1-D positional convolution with residual, a stack of pre-norm
//! Transformer encoder layers (16 heads, GELU FFN), a final LayerNorm, and
//! a character-level CTC head decoded greedily.

use crate::conformer::Norm;
use crate::gguf::{Gguf, TensorSource};
use crate::load::{key_usize, mat, norm, vecw};
use crate::ops::{conv_len, Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};
use crate::parakeet::Word;
use crate::sensevoice::ctc_collapse;

/// One 1-D convolutional layer of the waveform feature extractor.
pub struct FeLayer {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
    pub stride: usize,
    /// `conv_w` column width (`kernel * c_in` rounded up to a multiple of 8
    /// when needed for Vulkan `matmul` alignment).
    pub padded_cols: usize,
    /// Conv weight stored as `[c_out][padded_cols]` to match `Ops::unfold1d`.
    pub conv_w: Weight,
    pub conv_b: Weight,
    pub ln: Norm,
}

/// One group of the grouped 1-D positional convolution.
pub struct PosGroup {
    /// Weight `[g_c][pos_kernel * g_c]` matching `Ops::unfold1d`.
    pub w: Weight,
    pub b: Weight,
}

/// One pre-norm Transformer encoder layer.
pub struct EncLayer {
    pub attn_ln: Norm,
    /// Fused `[3 * d_model][d_model]` Q, K, V projection.
    pub qkv: Weight,
    pub qkv_b: Weight,
    pub out: Weight,
    pub out_b: Weight,
    pub ffn_ln: Norm,
    pub fc1: Weight,
    pub fc1_b: Weight,
    pub fc2: Weight,
    pub fc2_b: Weight,
}

pub struct Omnilingual {
    pub sample_rate: usize,
    pub d_model: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub eps: f32,
    pub fe_dim: usize,
    pub fe_layers: Vec<FeLayer>,
    pub post_ln: Norm,
    pub proj_w: Weight,
    pub proj_b: Weight,
    pub pos_kernel: usize,
    pub pos_groups: usize,
    pub pos_conv: Vec<PosGroup>,
    pub layers: Vec<EncLayer>,
    pub enc_ln: Norm,
    pub ctc_w: Weight,
    pub ctc_b: Weight,
    pub vocab: Vec<String>,
    pub blank: usize,
}

/// Device buffers for one Omnilingual transcription up to `cap_samples` PCM
/// samples.
pub struct Plan {
    pub arena: ArenaId,
    pub cap_samples: usize,
    pub cap_frames: usize,
    pub audio: Buf,
    pub fe_a: Buf,
    pub fe_b: Buf,
    pub unfold: Buf,
    /// Zero-padded scratch for feature extractor layers whose `kernel * c_in`
    /// is not a multiple of 8 (layer 0 has `10 -> 16`). Only columns `0..raw`
    /// are ever written, so trailing padding columns remain zero across calls.
    pub fe_pad: Option<Buf>,
    pub pos_x: Buf,
    pub pos_out_g: Buf,
    pub cur: Buf,
    pub other: Buf,
    pub h: Buf,
    pub qkv: Buf,
    pub att: Buf,
    pub big: Buf,
    pub logits: Buf,
    pub best: Buf,
}

impl Omnilingual {
    /// Number of encoder frames produced from `n_samples` PCM samples.
    pub fn n_frames(&self, n_samples: usize) -> usize {
        let mut t = n_samples;
        for l in &self.fe_layers {
            t = conv_len(t, l.kernel, l.stride, 0);
        }
        t
    }

    /// Total waveform-to-frame stride (320 samples = 20 ms at 16 kHz).
    pub fn total_stride(&self) -> usize {
        let mut s = 1usize;
        for l in &self.fe_layers {
            s = s.saturating_mul(l.stride);
        }
        s
    }

    /// Frame duration in milliseconds as a rational `(num, den)`.
    pub fn frame_ms(&self) -> (i64, i64) {
        ((self.total_stride() * 1000) as i64, self.sample_rate.max(1) as i64)
    }

    /// Allocate device buffers in a new arena for clips up to `cap_samples`.
    pub fn plan(&self, ops: &mut dyn Ops, cap_samples: usize) -> Result<Plan, EngineError> {
        let mut t = cap_samples;
        let mut max_fe_buf = 0usize;
        let mut max_unfold = 0usize;
        let mut max_fe_pad = 0usize;
        for l in &self.fe_layers {
            let t_out = conv_len(t, l.kernel, l.stride, 0);
            let raw_cols = l.kernel * l.c_in;
            max_unfold = max_unfold.max(t_out * raw_cols);
            if l.padded_cols != raw_cols {
                max_fe_pad = max_fe_pad.max(t_out * l.padded_cols);
            }
            max_fe_buf = max_fe_buf.max(t_out * l.c_out);
            t = t_out;
        }
        let cap_frames = t.max(1);
        let d = self.d_model;
        let g_c = d / self.pos_groups;
        let pos_t_out = conv_len(cap_frames, self.pos_kernel, 1, self.pos_kernel / 2);
        max_unfold = max_unfold.max(pos_t_out * self.pos_kernel * g_c);

        let a = ops.arena_create();
        let plan = (|| -> Result<Plan, EngineError> {
            let fe_pad = if max_fe_pad > 0 { Some(ops.buffer(a, max_fe_pad)?) } else { None };
            Ok(Plan {
                arena: a,
                cap_samples,
                cap_frames,
                audio: ops.buffer(a, cap_samples.max(1))?,
                fe_a: ops.buffer(a, max_fe_buf.max(cap_frames * self.fe_dim))?,
                fe_b: ops.buffer(a, max_fe_buf.max(cap_frames * self.fe_dim))?,
                unfold: ops.buffer(a, max_unfold.max(1))?,
                fe_pad,
                pos_x: ops.buffer(a, cap_frames * g_c)?,
                pos_out_g: ops.buffer(a, cap_frames * g_c)?,
                cur: ops.buffer(a, cap_frames * d)?,
                other: ops.buffer(a, cap_frames * d)?,
                h: ops.buffer(a, cap_frames * d)?,
                qkv: ops.buffer(a, cap_frames * 3 * d)?,
                att: ops.buffer(a, cap_frames * d)?,
                big: ops.buffer(a, cap_frames * self.d_ff)?,
                logits: ops.buffer(a, cap_frames * self.vocab.len())?,
                best: ops.buffer(a, 2 * cap_frames)?,
            })
        })();
        if plan.is_err() {
            ops.arena_free(a);
        }
        plan
    }

    /// Queue the full Omnilingual forward pass (feature extractor, positional
    /// convolution, Transformer encoder, CTC head, and per-frame argmax) on
    /// the `n_samples` normalized PCM samples already uploaded to `plan.audio`.
    /// Returns the number of output frames `t` written into `plan.best`.
    pub fn run(&self, ops: &mut dyn Ops, plan: &Plan, n_samples: usize) -> usize {
        let eps = self.eps;
        let mut t = n_samples;
        let mut src = plan.audio;
        let mut alt = plan.fe_a;
        let mut dst = plan.fe_b;

        for l in &self.fe_layers {
            let t_out = conv_len(t, l.kernel, l.stride, 0);
            let raw_cols = l.kernel * l.c_in;
            ops.unfold1d(src, plan.unfold, t, l.c_in, l.kernel, l.stride, 0, false);
            let mm_in = if l.padded_cols != raw_cols {
                let pad_buf = plan.fe_pad.expect("fe_pad allocated for unaligned conv");
                ops.copy_cols(plan.unfold, pad_buf, t_out, raw_cols, raw_cols, l.padded_cols, 0);
                pad_buf
            } else {
                plan.unfold
            };
            ops.matmul(mm_in, &l.conv_w, Some(&l.conv_b), dst, t_out, Act::None, 0.0);
            ops.layer_norm(dst, alt, t_out, l.c_out, &l.ln.gamma, &l.ln.beta, eps);
            ops.activate(alt, dst, t_out * l.c_out, Act::Gelu);
            t = t_out;
            src = dst;
            let tmp = alt;
            alt = dst;
            dst = tmp;
        }

        // Post-extract LayerNorm and projection from fe_dim -> d_model.
        ops.layer_norm(src, dst, t, self.fe_dim, &self.post_ln.gamma, &self.post_ln.beta, eps);
        ops.matmul(dst, &self.proj_w, Some(&self.proj_b), plan.cur, t, Act::None, 0.0);

        // Grouped 1-D positional convolution (pad = kernel / 2, taking the
        // first `t` frames to drop the trailing frame for even kernel sizes),
        // GELU, and residual add into `plan.cur`.
        let d = self.d_model;
        let g_c = d / self.pos_groups;
        let pad = self.pos_kernel / 2;
        for (g, pg) in self.pos_conv.iter().enumerate() {
            ops.copy_cols(plan.cur.view(g * g_c), plan.pos_x, t, g_c, d, g_c, 0);
            ops.unfold1d(plan.pos_x, plan.unfold, t, g_c, self.pos_kernel, 1, pad, false);
            ops.matmul(plan.unfold, &pg.w, Some(&pg.b), plan.pos_out_g, t, Act::Gelu, 0.0);
            ops.copy_cols(plan.pos_out_g, plan.other, t, g_c, g_c, d, g * g_c);
        }
        ops.add_to(plan.other, plan.cur, t * d);

        // Pre-norm Transformer encoder layers.
        let dk = d / self.heads;
        for l in &self.layers {
            ops.layer_norm(plan.cur, plan.h, t, d, &l.attn_ln.gamma, &l.attn_ln.beta, eps);
            ops.matmul(plan.h, &l.qkv, Some(&l.qkv_b), plan.qkv, t, Act::None, 0.0);
            ops.attention(plan.qkv, plan.att, t, self.heads, dk, None);
            ops.matmul(plan.att, &l.out, Some(&l.out_b), plan.cur, t, Act::None, 1.0);

            ops.layer_norm(plan.cur, plan.h, t, d, &l.ffn_ln.gamma, &l.ffn_ln.beta, eps);
            ops.matmul(plan.h, &l.fc1, Some(&l.fc1_b), plan.big, t, Act::Gelu, 0.0);
            ops.matmul(plan.big, &l.fc2, Some(&l.fc2_b), plan.cur, t, Act::None, 1.0);
        }

        // Final LayerNorm + CTC projection + greedy argmax per frame.
        ops.layer_norm(plan.cur, plan.h, t, d, &self.enc_ln.gamma, &self.enc_ln.beta, eps);
        ops.matmul(plan.h, &self.ctc_w, Some(&self.ctc_b), plan.logits, t, Act::None, 0.0);
        ops.argmax_rows(plan.logits, plan.best, t, self.vocab.len());
        t
    }

    /// Collapse `plan.best` (read into `best[..2 * t]`) into `(text, tokens, words)`.
    pub fn decode_best(&self, best: &[f32], t: usize) -> (String, Vec<usize>, Vec<Word>) {
        let runs = ctc_collapse(best, t, self.blank);
        let tokens: Vec<usize> = runs.iter().map(|r| r.0).collect();
        let text = detokenize(&self.vocab, &tokens);
        let words = words(&self.vocab, &runs, self.frame_ms());
        (text, tokens, words)
    }
}

/// Zero-mean, unit-variance normalization per utterance (with `eps = 1e-5`),
/// matching wav2vec 2.0 / Omnilingual waveform preprocessing.
pub fn normalize_audio(samples: &[f32], out: &mut [f32]) {
    let n = samples.len();
    assert!(out.len() >= n);
    if n == 0 {
        return;
    }
    let mut sum = 0.0f64;
    for &s in samples {
        sum += s as f64;
    }
    let mean = sum / n as f64;
    let mut var = 0.0f64;
    for &s in samples {
        let d = s as f64 - mean;
        var += d * d;
    }
    let inv_std = (1.0 / (var / n as f64 + 1e-5).sqrt()) as f32;
    let mean_f32 = mean as f32;
    for i in 0..n {
        out[i] = (samples[i] - mean_f32) * inv_std;
    }
}

fn is_special(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() >= 2 && b[0] == b'<' && b[b.len() - 1] == b'>'
}

/// Character-level detokenization: drop `<...>` special tokens and trim.
pub fn detokenize(vocab: &[String], tokens: &[usize]) -> String {
    let mut out = String::new();
    for &id in tokens {
        if let Some(tok) = vocab.get(id) {
            if !is_special(tok) {
                out.push_str(tok);
            }
        }
    }
    out.trim().to_string()
}

/// Word timestamps from character-level CTC runs `(token_id, first_frame, n_frames)`.
pub fn words(vocab: &[String], runs: &[(usize, usize, usize)], frame_ms: (i64, i64)) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::new();
    let mut cur = String::new();
    let mut f0 = 0usize;
    let mut f1 = 0usize;
    let to_ms = |f: usize| (f as i64 * frame_ms.0) / frame_ms.1;

    for &(id, frame, dur) in runs {
        let Some(tok) = vocab.get(id) else {
            continue;
        };
        if is_special(tok) {
            continue;
        }
        if tok.trim().is_empty() {
            if !cur.is_empty() {
                out.push(Word { text: std::mem::take(&mut cur), t0_ms: to_ms(f0), t1_ms: to_ms(f1) });
            }
            continue;
        }
        if cur.is_empty() {
            f0 = frame;
        }
        cur.push_str(tok);
        f1 = frame + dur;
    }
    if !cur.is_empty() {
        out.push(Word { text: cur, t0_ms: to_ms(f0), t1_ms: to_ms(f1) });
    }
    out
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Omnilingual, String> {
    if g.get_str("general.architecture")? != "omnilingual" {
        return Err(String::from("not an omnilingual model"));
    }
    let key = |k: &str| key_usize(g, &format!("omnilingual.{}", k));
    let sample_rate = key("sample_rate")?;
    let d = key("d_model")?;
    let heads = key("n_heads")?;
    let d_ff = key("d_ff")?;
    let n_layers = key("n_layers")?;
    let eps = g.get_f64("omnilingual.layer_norm_eps").unwrap_or(1e-5) as f32;
    let n_fe = key("fe.n_layers")?;
    let fe_dim = key("fe.dim")?;
    let pos_kernel = key("pos_conv.kernel")?;
    let pos_groups = key("pos_conv.groups")?;
    let blank = key("blank_id").unwrap_or(0);

    if sample_rate == 0 || d == 0 || heads == 0 || d % heads != 0 || d_ff == 0 || n_layers == 0 || n_fe == 0 || fe_dim == 0 || pos_kernel == 0 || pos_groups == 0 || d % pos_groups != 0 {
        return Err(String::from("bad omnilingual hyperparameters"));
    }

    let mut fe_layers = Vec::with_capacity(n_fe);
    for i in 0..n_fe {
        let c_in = key(&format!("fe.{}.c_in", i))?;
        let c_out = key(&format!("fe.{}.c_out", i))?;
        let kernel = key(&format!("fe.{}.kernel", i))?;
        let stride = key(&format!("fe.{}.stride", i))?;
        if c_in == 0 || c_out == 0 || kernel == 0 || stride == 0 {
            return Err(format!("bad omnilingual feature extractor layer {}", i));
        }
        let cols = kernel * c_in;
        let padded_cols = (cols + 7) & !7;
        let w_name = format!("fe.{}.conv.weight", i);
        let conv_w = if padded_cols != cols {
            let raw = crate::load::host(g, src, &w_name, &[cols as u64, c_out as u64])?;
            let mut padded = vec![0.0f32; c_out * padded_cols];
            for r in 0..c_out {
                padded[r * padded_cols..r * padded_cols + cols].copy_from_slice(&raw[r * cols..(r + 1) * cols]);
            }
            ops.weight_f32(&padded, c_out, padded_cols).map_err(|e| format!("{}: {}", w_name, e))?
        } else {
            mat(g, src, ops, &w_name, &[cols as u64, c_out as u64], c_out, cols)?
        };
        fe_layers.push(FeLayer {
            c_in,
            c_out,
            kernel,
            stride,
            padded_cols,
            conv_w,
            conv_b: vecw(g, src, ops, &format!("fe.{}.conv.bias", i), c_out)?,
            ln: norm(g, src, ops, &format!("fe.{}.ln", i), c_out)?,
        });
    }
    if fe_layers[n_fe - 1].c_out != fe_dim {
        return Err(String::from("feature extractor output width does not match fe.dim"));
    }

    let post_ln = norm(g, src, ops, "fe.post_ln", fe_dim)?;
    let proj_w = mat(g, src, ops, "fe.proj.weight", &[fe_dim as u64, d as u64], d, fe_dim)?;
    let proj_b = vecw(g, src, ops, "fe.proj.bias", d)?;

    let g_c = d / pos_groups;
    let pos_cols = pos_kernel * g_c;
    let mut pos_conv = Vec::with_capacity(pos_groups);
    for grp in 0..pos_groups {
        pos_conv.push(PosGroup {
            w: mat(g, src, ops, &format!("pos_conv.{}.weight", grp), &[pos_cols as u64, g_c as u64], g_c, pos_cols)?,
            b: vecw(g, src, ops, &format!("pos_conv.{}.bias", grp), g_c)?,
        });
    }

    let (d64, ff64) = (d as u64, d_ff as u64);
    let mut layers = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{}.{}", i, s);
        layers.push(EncLayer {
            attn_ln: norm(g, src, ops, &p("attn_ln"), d)?,
            qkv: mat(g, src, ops, &p("attn_qkv.weight"), &[d64, 3 * d64], 3 * d, d)?,
            qkv_b: vecw(g, src, ops, &p("attn_qkv.bias"), 3 * d)?,
            out: mat(g, src, ops, &p("attn_out.weight"), &[d64, d64], d, d)?,
            out_b: vecw(g, src, ops, &p("attn_out.bias"), d)?,
            ffn_ln: norm(g, src, ops, &p("ffn_ln"), d)?,
            fc1: mat(g, src, ops, &p("ffn_up.weight"), &[d64, ff64], d_ff, d)?,
            fc1_b: vecw(g, src, ops, &p("ffn_up.bias"), d_ff)?,
            fc2: mat(g, src, ops, &p("ffn_down.weight"), &[ff64, d64], d, d_ff)?,
            fc2_b: vecw(g, src, ops, &p("ffn_down.bias"), d)?,
        });
    }

    let enc_ln = norm(g, src, ops, "enc_ln", d)?;
    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    let n_vocab = vocab.len();
    if blank >= n_vocab {
        return Err(String::from("omnilingual blank_id out of range"));
    }
    let ctc_w = mat(g, src, ops, "ctc.weight", &[d64, n_vocab as u64], n_vocab, d)?;
    let ctc_b = vecw(g, src, ops, "ctc.bias", n_vocab)?;

    Ok(Omnilingual {
        sample_rate,
        d_model: d,
        heads,
        d_ff,
        eps,
        fe_dim,
        fe_layers,
        post_ln,
        proj_w,
        proj_b,
        pos_kernel,
        pos_groups,
        pos_conv,
        layers,
        enc_ln,
        ctc_w,
        ctc_b,
        vocab,
        blank,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_audio_zero_mean_unit_var() {
        let input = [1.0f32, 3.0, 5.0, 7.0];
        let mut out = [0.0f32; 4];
        normalize_audio(&input, &mut out);
        let mean: f32 = out.iter().sum::<f32>() / out.len() as f32;
        let var: f32 = out.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / out.len() as f32;
        assert!(mean.abs() < 1e-6, "mean={mean}");
        assert!((var - 1.0).abs() < 1e-4, "var={var}");
    }

    #[test]
    fn detokenize_and_words_character_ctc() {
        let vocab: Vec<String> = ["<s>", "<pad>", "</s>", "<unk>", " ", "h", "i", "t", "e", "s"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        // Frames: blank, h, h, i, blank, space, t, e, s, t, <unk>
        let ids = [0usize, 5, 5, 6, 0, 4, 7, 8, 9, 7, 3];
        let mut best = vec![0.0f32; 2 * ids.len()];
        for (i, &id) in ids.iter().enumerate() {
            best[2 * i] = id as f32;
        }
        let runs = ctc_collapse(&best, ids.len(), 0);
        let tokens: Vec<usize> = runs.iter().map(|r| r.0).collect();
        assert_eq!(detokenize(&vocab, &tokens), "hi test");
        let ws = words(&vocab, &runs, (20, 1));
        assert_eq!(ws.len(), 2);
        assert_eq!(ws[0].text, "hi");
        assert_eq!((ws[0].t0_ms, ws[0].t1_ms), (20, 80));
        assert_eq!(ws[1].text, "test");
        assert_eq!((ws[1].t0_ms, ws[1].t1_ms), (120, 200));
    }

    #[test]
    fn real_model_cpu_transcribe() {
        let Ok(model_path) = std::env::var("VOXASR_TEST_OMNILINGUAL_GGUF") else {
            return;
        };
        let Ok(wav_path) = std::env::var("VOXASR_TEST_WAV") else {
            return;
        };
        let src = crate::gguf::FileSource::open(&model_path).expect("open gguf file");
        let g = crate::gguf::read_header(&src).expect("read gguf header");
        let par: std::sync::Arc<dyn crate::par::Parallel> = std::sync::Arc::new(crate::par::Serial);
        let mut loader = crate::cpu::CpuLoader::new(par.clone());
        let m = load(&g, &src, &mut loader).expect("load omnilingual");
        let weights = loader.finish();
        let mut ops = crate::cpu::CpuOps::new(weights, &crate::kernels::PORTABLE, par);

        let wav = std::fs::read(&wav_path).expect("read wav");
        let pcm = crate::wav::parse(&wav).expect("decode wav");
        let n = pcm.len().min(m.sample_rate * 8);
        let mut norm_pcm = vec![0.0f32; n];
        normalize_audio(&pcm[..n], &mut norm_pcm);

        let plan = m.plan(&mut ops, n).expect("plan");
        ops.upload(plan.audio, &norm_pcm).expect("upload");
        let t = m.run(&mut ops, &plan, n);
        ops.flush().expect("flush");
        let mut best = vec![0.0f32; 2 * t];
        ops.read(plan.best, &mut best).expect("read best");
        let (text, _tokens, _words) = m.decode_best(&best, t);
        assert!(!text.is_empty(), "empty transcript");
    }
}
