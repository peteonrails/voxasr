//! Dolphin (DataoceanAI / Sherpa-ONNX) E-Branchformer CTC model definition.
//!
//! Pipeline: 80-dim librosa/Slaney log-mel filterbank (16 kHz, 512 FFT, 500
//! window, 160 hop, Hann window, no pre-emphasis) -> global CMVN
//! `(x - mean) * invstd` -> 4x Conv2d subsampling (two 3x3 stride-2 pad-0
//! convs + ReLU, linear projection, `sqrt(d_model)` scale) -> N E-Branchformer
//! encoder layers (Macaron FF1, parallel relative-position MHSA and cgMLP with
//! Convolutional Spatial Gating Unit, depthwise-conv merge + residual +
//! merge_proj, Macaron FF2, final LayerNorm) -> post-encoder LayerNorm -> CTC
//! linear head -> greedy CTC collapse.

use crate::conformer::{rel_positions, Norm};
use crate::gguf::{Gguf, TensorSource};
use crate::load::{host, key_usize, mat, norm, vecw};
use crate::mel::MelConfig;
use crate::ops::{conv_len, Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};

/// Output frames per subsampling chunk (5.12 s at 40 ms / frame), bounding the
/// conv2 im2col workspace to ~44 MB regardless of clip length.
const SUB_CHUNK: usize = 128;

pub struct Subsampler {
    pub channels: usize,
    pub conv0_w: Weight,
    pub conv0_b: Weight,
    pub conv2_w: Weight,
    pub conv2_b: Weight,
    pub out_w: Weight,
    pub out_b: Weight,
}

/// One E-Branchformer encoder block.
pub struct Layer {
    pub norm_ff_mac: Norm,
    pub ff_mac_w1: Weight,
    pub ff_mac_b1: Weight,
    pub ff_mac_w2: Weight,
    pub ff_mac_b2: Weight,

    pub norm_mha: Norm,
    pub qkv: Weight,
    pub qkv_b: Weight,
    pub pos: Weight,
    pub bias_u: Weight,
    pub bias_v: Weight,
    pub attn_out: Weight,
    pub attn_out_b: Weight,

    pub norm_mlp: Norm,
    pub cgmlp_proj1: Weight,
    pub cgmlp_proj1_b: Weight,
    pub csgu_norm: Norm,
    pub csgu_conv_w: Weight,
    pub csgu_conv_b: Weight,
    pub cgmlp_proj2: Weight,
    pub cgmlp_proj2_b: Weight,

    /// Depthwise conv fusion kernel `[2d][k]` with its identity residual
    /// folded into the centre tap.
    pub dw_fusion_w: Weight,
    pub dw_fusion_b: Weight,
    pub merge_proj: Weight,
    pub merge_proj_b: Weight,

    pub norm_ff: Norm,
    pub ff_w1: Weight,
    pub ff_b1: Weight,
    pub ff_w2: Weight,
    pub ff_b2: Weight,

    pub norm_final: Norm,
}

pub struct Dolphin {
    pub mel: MelConfig,
    pub cmvn_mean: Vec<f32>,
    pub cmvn_invstd: Vec<f32>,
    pub d_model: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub cgmlp_dim: usize,
    pub kernel: usize,
    pub eps: f32,
    pub sub: Subsampler,
    pub layers: Vec<Layer>,
    pub after_norm: Norm,
    pub ctc_w: Weight,
    pub ctc_b: Weight,
    pub vocab: Vec<String>,
    pub blank: usize,
}

/// Activation buffers for clips up to `cap_mel` mel frames.
pub struct Plan {
    pub arena: ArenaId,
    pub cap_mel: usize,
    pub cap_t: usize,
    pub mel: Buf,
    pub im2col0: Buf,
    pub s1: Buf,
    pub im2col1: Buf,
    pub s2: Buf,
    pub x: Buf,
    pub x2: Buf,
    pub h: Buf,
    pub big: Buf,
    pub pos_in: Buf,
    pub pos_p: Buf,
    pub att: Buf,
    pub branch1: Buf,
    pub branch2: Buf,
    pub gate_a: Buf,
    pub gate_b: Buf,
    pub gate_c: Buf,
    pub logits: Buf,
    pub best: Buf,
}

/// Encoder output frames for `n_mel` feature frames (two 3x3 stride-2 pad-0 convs).
pub fn out_len(n_mel: usize) -> usize {
    conv_len(conv_len(n_mel, 3, 2, 0), 3, 2, 0)
}

impl Dolphin {
    /// Apply global CMVN in place on `n_frames` rows of `[n_mels]` features.
    pub fn apply_cmvn(&self, mel: &mut [f32], n_frames: usize) {
        let m = self.mel.n_mels;
        for r in 0..n_frames {
            let row = &mut mel[r * m..(r + 1) * m];
            for c in 0..m {
                row[c] = (row[c] - self.cmvn_mean[c]) * self.cmvn_invstd[c];
            }
        }
    }

    /// Frame step in milliseconds as a rational `(num, den)`: 4x subsampling
    /// over `mel.hop`.
    pub fn frame_ms(&self) -> (i64, i64) {
        ((4 * self.mel.hop * 1000) as i64, self.mel.sample_rate.max(1) as i64)
    }

    /// Allocate activation buffers for clips up to `cap_mel` mel frames.
    pub fn plan(&self, ops: &mut dyn Ops, cap_mel: usize) -> Result<Plan, EngineError> {
        let f0 = self.mel.n_mels;
        let f1 = conv_len(f0, 3, 2, 0);
        let f2 = conv_len(f1, 3, 2, 0);
        let t1_cap = conv_len(cap_mel, 3, 2, 0);
        let t2_cap = conv_len(t1_cap, 3, 2, 0).max(1);
        let c = self.sub.channels;
        let d = self.d_model;
        let half_mlp = self.cgmlp_dim / 2;
        let merge_dim = half_mlp.max(2 * d);
        let wide = self.d_ff.max(self.cgmlp_dim).max(3 * d);

        let w2 = t2_cap.min(SUB_CHUNK);
        let w1 = (2 * w2 + 1).min(t1_cap.max(1));

        let a = ops.arena_create();
        let plan = (|| -> Result<Plan, EngineError> {
            Ok(Plan {
                arena: a,
                cap_mel,
                cap_t: t2_cap,
                mel: ops.buffer(a, cap_mel * f0)?,
                im2col0: ops.buffer(a, w1 * f1 * 16)?,
                s1: ops.buffer(a, w1 * f1 * c)?,
                im2col1: ops.buffer(a, w2 * f2 * 9 * c)?,
                s2: ops.buffer(a, w2 * f2 * c)?,
                x: ops.buffer(a, t2_cap * d)?,
                x2: ops.buffer(a, t2_cap * d)?,
                h: ops.buffer(a, t2_cap * d)?,
                big: ops.buffer(a, t2_cap * wide)?,
                pos_in: ops.buffer(a, (2 * t2_cap - 1) * d)?,
                pos_p: ops.buffer(a, (2 * t2_cap - 1) * d)?,
                att: ops.buffer(a, t2_cap * d)?,
                branch1: ops.buffer(a, t2_cap * d)?,
                branch2: ops.buffer(a, t2_cap * d)?,
                gate_a: ops.buffer(a, t2_cap * merge_dim)?,
                gate_b: ops.buffer(a, t2_cap * merge_dim)?,
                gate_c: ops.buffer(a, t2_cap * merge_dim)?,
                logits: ops.buffer(a, t2_cap * self.vocab.len())?,
                best: ops.buffer(a, 2 * t2_cap)?,
            })
        })();
        if plan.is_err() {
            ops.arena_free(a);
        }
        plan
    }

    /// Populate `plan.pos_in` with the sinusoidal relative position table for
    /// `plan.cap_t` frames.
    pub fn init_plan(&self, ops: &mut dyn Ops, plan: &Plan, pos_table: &mut Vec<f32>) -> Result<(), EngineError> {
        let rows = 2 * plan.cap_t - 1;
        pos_table.resize(rows * self.d_model, 0.0);
        rel_positions(plan.cap_t, self.d_model, pos_table);
        ops.write(plan.pos_in, pos_table)
    }

    /// Queue 4x Conv2d subsampling (`plan.mel` -> `plan.x`) for `n_mel` frames.
    /// Returns the number of output frames `t`.
    pub fn subsample(&self, ops: &mut dyn Ops, plan: &Plan, n_mel: usize) -> usize {
        let s = &self.sub;
        let c = s.channels;
        let f0 = self.mel.n_mels;
        let f1 = conv_len(f0, 3, 2, 0);
        let f2 = conv_len(f1, 3, 2, 0);
        let t = out_len(n_mel);

        // Process conv0 + conv2 in chunks of SUB_CHUNK output frames. Because
        // both convs have pad = 0, output frames [q0, q1) depend strictly on
        // s1 frames [2*q0, 2*q1 + 1) and mel frames [4*q0, 4*q1 + 3).
        let mut q0 = 0;
        while q0 < t {
            let q1 = (q0 + SUB_CHUNK).min(t);
            let n2 = q1 - q0;
            let n1 = 2 * n2 + 1;
            let n0 = 4 * n2 + 3;
            let mel_start = 4 * q0;
            ops.unfold2d(plan.mel.view(mel_start * f0), plan.im2col0, n0, f0, 1, 2, 0, 0, 0, 0);
            ops.matmul(plan.im2col0, &s.conv0_w, Some(&s.conv0_b), plan.s1, n1 * f1, Act::Relu, 0.0);
            ops.unfold2d(plan.s1, plan.im2col1, n1, f1, c, 2, 0, 0, 0, 0);
            ops.matmul(plan.im2col1, &s.conv2_w, Some(&s.conv2_b), plan.s2, n2 * f2, Act::Relu, 0.0);
            ops.matmul(plan.s2, &s.out_w, Some(&s.out_b), plan.h, n2, Act::None, 0.0);
            ops.copy_cols(plan.h, plan.x.view(q0 * self.d_model), n2, self.d_model, self.d_model, self.d_model, 0);
            q0 = q1;
        }
        // ESPnet RelPositionalEncoding scales embeddings by sqrt(d_model).
        let scale = (self.d_model as f32).sqrt();
        ops.scale_add(plan.x, plan.x, plan.x, t * self.d_model, scale, 0.0);
        t
    }

    /// Queue the full Dolphin encoder + CTC head + per-frame argmax (`plan.best`)
    /// for `n_mel` frames already uploaded to `plan.mel`. Returns `t` (number
    /// of CTC frames).
    pub fn run(&self, ops: &mut dyn Ops, plan: &Plan, n_mel: usize) -> usize {
        let t = self.subsample(ops, plan, n_mel);
        let d = self.d_model;
        let dk = d / self.heads;
        let half_mlp = self.cgmlp_dim / 2;
        let left = (self.kernel - 1) / 2;
        let eps = self.eps;
        let pos = plan.pos_in.view((plan.cap_t - t) * d);

        let mut cur = plan.x;
        let mut other = plan.x2;
        for l in &self.layers {
            // 1. Macaron FFN 1 (residual scale 0.5).
            ops.layer_norm(cur, plan.h, t, d, &l.norm_ff_mac.gamma, &l.norm_ff_mac.beta, eps);
            ops.matmul(plan.h, &l.ff_mac_w1, Some(&l.ff_mac_b1), plan.big, t, Act::Silu, 0.0);
            ops.matmul(plan.big, &l.ff_mac_w2, Some(&l.ff_mac_b2), cur, t, Act::None, 0.5);

            // 2. Branch 1: relative-position multi-head self-attention.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_mha.gamma, &l.norm_mha.beta, eps);
            ops.matmul(plan.h, &l.qkv, Some(&l.qkv_b), plan.big, t, Act::None, 0.0);
            ops.matmul(pos, &l.pos, None, plan.pos_p, 2 * t - 1, Act::None, 0.0);
            ops.rel_attention(plan.big, plan.pos_p, &l.bias_u, &l.bias_v, plan.att, t, self.heads, dk, 0);
            ops.matmul(plan.att, &l.attn_out, Some(&l.attn_out_b), plan.branch1, t, Act::None, 0.0);

            // 3. Branch 2: cgMLP with Convolutional Spatial Gating Unit (CSGU).
            ops.layer_norm(cur, plan.h, t, d, &l.norm_mlp.gamma, &l.norm_mlp.beta, eps);
            ops.matmul(plan.h, &l.cgmlp_proj1, Some(&l.cgmlp_proj1_b), plan.big, t, Act::Gelu, 0.0);
            // Split [t][2 * half_mlp] into gate_a (first half) and gate_b (second half).
            ops.copy_cols(plan.big, plan.gate_a, t, half_mlp, self.cgmlp_dim, half_mlp, 0);
            ops.copy_cols(plan.big.view(half_mlp), plan.gate_b, t, half_mlp, self.cgmlp_dim, half_mlp, 0);
            ops.layer_norm(plan.gate_b, plan.gate_c, t, half_mlp, &l.csgu_norm.gamma, &l.csgu_norm.beta, eps);
            ops.dwconv1d(plan.gate_c, plan.gate_b, t, half_mlp, &l.csgu_conv_w, Some(&l.csgu_conv_b), left);
            ops.mul(plan.gate_a, plan.gate_b, plan.gate_c, t * half_mlp);
            ops.matmul(plan.gate_c, &l.cgmlp_proj2, Some(&l.cgmlp_proj2_b), plan.branch2, t, Act::None, 0.0);

            // 4. Merge: concat([branch1, branch2]) -> dw_fusion (with +1 residual folded) -> merge_proj -> add to cur.
            ops.copy_cols(plan.branch1, plan.gate_a, t, d, d, 2 * d, 0);
            ops.copy_cols(plan.branch2, plan.gate_a, t, d, d, 2 * d, d);
            ops.dwconv1d(plan.gate_a, plan.gate_b, t, 2 * d, &l.dw_fusion_w, Some(&l.dw_fusion_b), left);
            ops.matmul(plan.gate_b, &l.merge_proj, Some(&l.merge_proj_b), cur, t, Act::None, 1.0);

            // 5. Macaron FFN 2 (residual scale 0.5).
            ops.layer_norm(cur, plan.h, t, d, &l.norm_ff.gamma, &l.norm_ff.beta, eps);
            ops.matmul(plan.h, &l.ff_w1, Some(&l.ff_b1), plan.big, t, Act::Silu, 0.0);
            ops.matmul(plan.big, &l.ff_w2, Some(&l.ff_b2), cur, t, Act::None, 0.5);

            // 6. Final LayerNorm.
            ops.layer_norm(cur, other, t, d, &l.norm_final.gamma, &l.norm_final.beta, eps);
            let tmp = cur;
            cur = other;
            other = tmp;
        }

        // Post-encoder norm + CTC linear head + per-frame argmax.
        ops.layer_norm(cur, other, t, d, &self.after_norm.gamma, &self.after_norm.beta, eps);
        ops.matmul(other, &self.ctc_w, Some(&self.ctc_b), plan.logits, t, Act::None, 0.0);
        ops.argmax_rows(plan.logits, plan.best, t, self.vocab.len());
        t
    }
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Dolphin, String> {
    if g.get_str("general.architecture")? != "dolphin" {
        return Err(String::from("not a dolphin model"));
    }
    let key = |k: &str| key_usize(g, &format!("stt.dolphin.{}", k));
    let n_blocks = key("encoder.n_blocks")?;
    let d = key("encoder.d_model")?;
    let heads = key("encoder.n_heads")?;
    let d_ff = key("encoder.d_ff")?;
    let cgmlp_dim = key("encoder.cgmlp_dim")?;
    let kernel = key("encoder.kernel_size")?;
    let sub_c = key("encoder.subsampling_channels")?;
    let eps = g.get_f64("stt.dolphin.encoder.layer_norm_eps").unwrap_or(1e-12) as f32;

    if n_blocks == 0 || heads == 0 || d % heads != 0 || cgmlp_dim % 2 != 0 || kernel % 2 != 1 {
        return Err(String::from("bad Dolphin encoder hyperparameters"));
    }
    let dk = d / heads;
    let half_mlp = cgmlp_dim / 2;

    let n_mels = key_usize(g, "stt.frontend.num_mels")?;
    let mel = MelConfig {
        sample_rate: key_usize(g, "stt.frontend.sample_rate")?,
        n_fft: key_usize(g, "stt.frontend.n_fft")?,
        win_length: key_usize(g, "stt.frontend.win_length")?,
        hop: key_usize(g, "stt.frontend.hop_length")?,
        n_mels,
        f_min: g.get_f64("stt.frontend.f_min")?,
        f_max: g.get_f64("stt.frontend.f_max")?,
        preemph: 0.0,
        normalize: false,
    };

    let cmvn_mean = host(g, src, "frontend.cmvn.mean", &[n_mels as u64])?;
    let cmvn_invstd = host(g, src, "frontend.cmvn.invstd", &[n_mels as u64])?;

    let f1 = conv_len(n_mels, 3, 2, 0);
    let f2 = conv_len(f1, 3, 2, 0);
    let (d64, ff64, mlp64, half64, sub64) = (d as u64, d_ff as u64, cgmlp_dim as u64, half_mlp as u64, sub_c as u64);

    // Pad conv0 weight rows from 9 to 16 to match `Ops::unfold2d`'s 8-aligned row width.
    let conv0_raw = host(g, src, "enc.sub.conv0.weight", &[9, sub64])?;
    let mut conv0_pad = vec![0.0f32; sub_c * 16];
    for ch in 0..sub_c {
        conv0_pad[ch * 16..ch * 16 + 9].copy_from_slice(&conv0_raw[ch * 9..ch * 9 + 9]);
    }
    let conv0_w = ops.weight_f32(&conv0_pad, sub_c, 16).map_err(|e| format!("enc.sub.conv0.weight: {}", e))?;

    let sub = Subsampler {
        channels: sub_c,
        conv0_w,
        conv0_b: vecw(g, src, ops, "enc.sub.conv0.bias", sub_c)?,
        conv2_w: mat(g, src, ops, "enc.sub.conv2.weight", &[9 * sub64, sub64], sub_c, 9 * sub_c)?,
        conv2_b: vecw(g, src, ops, "enc.sub.conv2.bias", sub_c)?,
        out_w: mat(g, src, ops, "enc.sub.out.weight", &[(f2 * sub_c) as u64, d64], d, f2 * sub_c)?,
        out_b: vecw(g, src, ops, "enc.sub.out.bias", d)?,
    };

    let mut layers = Vec::with_capacity(n_blocks);
    let centre = (kernel - 1) / 2;
    for i in 0..n_blocks {
        let p = format!("enc.blk.{}", i);
        let n = |s: &str| format!("{}.{}", p, s);

        // Fold identity residual (`+ cat`) into the centre tap of `dw_fusion`.
        let mut dw_fusion = host(g, src, &n("dw_fusion.weight"), &[kernel as u64, 2 * d64])?;
        for ch in 0..2 * d {
            dw_fusion[ch * kernel + centre] += 1.0;
        }
        let dw_fusion_w = ops.weight_f32(&dw_fusion, 2 * d, kernel).map_err(|e| format!("{}: {}", n("dw_fusion.weight"), e))?;

        layers.push(Layer {
            norm_ff_mac: norm(g, src, ops, &n("norm_ff_mac"), d)?,
            ff_mac_w1: mat(g, src, ops, &n("ff_mac.w1.weight"), &[d64, ff64], d_ff, d)?,
            ff_mac_b1: vecw(g, src, ops, &n("ff_mac.w1.bias"), d_ff)?,
            ff_mac_w2: mat(g, src, ops, &n("ff_mac.w2.weight"), &[ff64, d64], d, d_ff)?,
            ff_mac_b2: vecw(g, src, ops, &n("ff_mac.w2.bias"), d)?,

            norm_mha: norm(g, src, ops, &n("norm_mha"), d)?,
            qkv: mat(g, src, ops, &n("attn.qkv.weight"), &[d64, 3 * d64], 3 * d, d)?,
            qkv_b: vecw(g, src, ops, &n("attn.qkv.bias"), 3 * d)?,
            pos: mat(g, src, ops, &n("attn.pos.weight"), &[d64, d64], d, d)?,
            bias_u: mat(g, src, ops, &n("attn.pos_bias_u"), &[dk as u64, heads as u64], heads, dk)?,
            bias_v: mat(g, src, ops, &n("attn.pos_bias_v"), &[dk as u64, heads as u64], heads, dk)?,
            attn_out: mat(g, src, ops, &n("attn.out.weight"), &[d64, d64], d, d)?,
            attn_out_b: vecw(g, src, ops, &n("attn.out.bias"), d)?,

            norm_mlp: norm(g, src, ops, &n("norm_mlp"), d)?,
            cgmlp_proj1: mat(g, src, ops, &n("cgmlp.proj1.weight"), &[d64, mlp64], cgmlp_dim, d)?,
            cgmlp_proj1_b: vecw(g, src, ops, &n("cgmlp.proj1.bias"), cgmlp_dim)?,
            csgu_norm: norm(g, src, ops, &n("cgmlp.csgu.norm"), half_mlp)?,
            csgu_conv_w: mat(g, src, ops, &n("cgmlp.csgu.conv.weight"), &[kernel as u64, half64], half_mlp, kernel)?,
            csgu_conv_b: vecw(g, src, ops, &n("cgmlp.csgu.conv.bias"), half_mlp)?,
            cgmlp_proj2: mat(g, src, ops, &n("cgmlp.proj2.weight"), &[half64, d64], d, half_mlp)?,
            cgmlp_proj2_b: vecw(g, src, ops, &n("cgmlp.proj2.bias"), d)?,

            dw_fusion_w,
            dw_fusion_b: vecw(g, src, ops, &n("dw_fusion.bias"), 2 * d)?,
            merge_proj: mat(g, src, ops, &n("merge_proj.weight"), &[2 * d64, d64], d, 2 * d)?,
            merge_proj_b: vecw(g, src, ops, &n("merge_proj.bias"), d)?,

            norm_ff: norm(g, src, ops, &n("norm_ff"), d)?,
            ff_w1: mat(g, src, ops, &n("ff.w1.weight"), &[d64, ff64], d_ff, d)?,
            ff_b1: vecw(g, src, ops, &n("ff.w1.bias"), d_ff)?,
            ff_w2: mat(g, src, ops, &n("ff.w2.weight"), &[ff64, d64], d, d_ff)?,
            ff_b2: vecw(g, src, ops, &n("ff.w2.bias"), d)?,

            norm_final: norm(g, src, ops, &n("norm_final"), d)?,
        });
    }

    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    let n_vocab = vocab.len();
    let blank = key_usize(g, "tokenizer.ggml.blank_token_id").unwrap_or(0);

    Ok(Dolphin {
        mel,
        cmvn_mean,
        cmvn_invstd,
        d_model: d,
        heads,
        d_ff,
        cgmlp_dim,
        kernel,
        eps,
        sub,
        layers,
        after_norm: norm(g, src, ops, "enc.after_norm", d)?,
        ctc_w: mat(g, src, ops, "ctc.head.weight", &[d64, n_vocab as u64], n_vocab, d)?,
        ctc_b: vecw(g, src, ops, "ctc.head.bias", n_vocab)?,
        vocab,
        blank,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{CpuLoader, CpuOps};
    use crate::gguf::{self, FileSource};
    use crate::kernels::PORTABLE;
    use crate::mel::Frontend;
    use crate::par::Serial;
    use crate::parakeet::detokenize;
    use crate::sensevoice::ctc_collapse;
    use std::sync::Arc;

    #[test]
    fn out_len_matches_two_pad0_stride2_convs() {
        assert_eq!(out_len(0), 0);
        assert_eq!(out_len(6), 0);
        assert_eq!(out_len(7), 1);
        assert_eq!(out_len(10), 1);
        assert_eq!(out_len(11), 2);
        assert_eq!(out_len(80), 19);
        assert_eq!(out_len(800), 199);
    }

    #[test]
    fn detokenize_drops_dolphin_language_tags() {
        let vocab = vec![
            String::from("<blank>"),
            String::from("<zh>"),
            String::from("<CN>"),
            String::from("▁你好"),
            String::from("世界"),
        ];
        assert_eq!(detokenize(&vocab, &[1, 2, 3, 4]), "你好世界");
    }

    #[test]
    fn dolphin_real_model_cpu_if_configured() {
        let (Ok(gguf_path), Ok(wav_path)) = (std::env::var("VOXASR_TEST_DOLPHIN_GGUF"), std::env::var("VOXASR_TEST_WAV")) else {
            return;
        };
        let src = FileSource::open(&gguf_path).expect("open dolphin gguf");
        let g = gguf::read_header(&src).expect("read gguf header");
        let par: Arc<dyn crate::par::Parallel> = Arc::new(Serial);
        let mut loader = CpuLoader::new(par.clone());
        let model = load(&g, &src, &mut loader).expect("load dolphin");
        let weights = loader.finish();
        let mut ops = CpuOps::new(weights, &PORTABLE, par.clone());

        let bytes = std::fs::read(&wav_path).expect("read wav file");
        let pcm = crate::wav::parse(&bytes).expect("parse wav");
        let frontend = Frontend::new(MelConfig {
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
        let n_mel = frontend.n_frames(pcm.len());
        let mut mel = vec![0.0f32; n_mel * model.mel.n_mels];
        frontend.compute(&pcm, &mut mel, par.as_ref());
        model.apply_cmvn(&mut mel, n_mel);

        let plan = model.plan(&mut ops, n_mel).expect("plan");
        let mut pos_table = Vec::new();
        model.init_plan(&mut ops, &plan, &mut pos_table).expect("init_plan");
        ops.upload(plan.mel, &mel).expect("upload");
        let t = model.run(&mut ops, &plan, n_mel);
        let mut best = vec![0.0f32; 2 * t];
        ops.read(plan.best, &mut best).expect("read best");
        let runs = ctc_collapse(&best, t, model.blank);
        let tokens: Vec<usize> = runs.iter().map(|r| r.0).collect();
        let text = detokenize(&model.vocab, &tokens);
        eprintln!("dolphin cpu ({} frames): {:?}", t, text);
        ops.arena_free(plan.arena);
    }
}
