//! NVIDIA Nemotron-3-Diarization (`general.architecture = "nemotron3_diar"`):
//! an 8-speaker end-to-end streaming neural diarizer in the Streaming
//! Sortformer lineage.
//!
//! Architecture:
//! 1. Log-mel frontend (128 mels, 16 kHz, n_fft 512, win 400, hop 160,
//!    pre-emphasis 0.97, unnormalized, using the checkpoint's BF16-stored
//!    `frontend.window` and `frontend.mel_filterbank`).
//! 2. `pre_encode`: x8 feature stacking (`[T_diar][sub * n_mels]`) followed
//!    by a bias-free linear projection to `d_model` (512).
//! 3. Concatenate `[spkcache | fifo | chunk_embs]` (no `xscaling`), apply
//!    `embed_norm`, then 31 pre-LN RoPE Transformer blocks (GELU FFN, full
//!    bidirectional self-attention, NeoX rotate-half RoPE), then `final_norm`.
//! 4. Diarization head: `encoder_proj` (512 -> 192), x8 subpixel Conv1d
//!    upsampler (`k=3, pad=1`, `192 -> 192 * 8`, zero-copy reshape to 10 ms
//!    frames), `ReLU -> fc1 -> ReLU -> single_spk_head -> Sigmoid` producing
//!    `[8 * T_cat][8]` speaker activity probabilities at 10 ms resolution.
//! 5. Host-side Arrival-Order Speaker Cache (AOSC) + FIFO updated on the x8
//!    average-pooled 80 ms probabilities, filling disabled slots with the
//!    learned silence embedding (`diar.sil_emb`).

use crate::conformer::Norm;
use crate::diarize::{Mode, Turn, Update};
use crate::gguf::{self, Gguf, TensorSource, TYPE_BF16};
use crate::load::{host, key_usize, mat_from, norm, vecw};
use crate::mel::{Frontend, MelConfig};
use crate::ops::{Act, ArenaId, Buf, DType, EngineError, Ops, Weight, WeightSink};
use crate::par::Parallel;
use crate::sortformer::Preset;

/// One pre-LN RoPE Transformer block.
pub struct Block {
    pub norm1: Norm,
    /// Fused Q, K, V projection `[3 * d][d]`, rows `[q | k | v]`, no bias.
    pub attn_qkv_w: Weight,
    pub attn_out_w: Weight,
    pub attn_out_b: Weight,
    pub norm2: Norm,
    pub ff_in_w: Weight,
    pub ff_in_b: Weight,
    pub ff_out_w: Weight,
    pub ff_out_b: Weight,
}

/// Chunk geometry and AOSC cache settings, in 80 ms encoder frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamParams {
    pub chunk_len: usize,
    pub left_context: usize,
    pub right_context: usize,
    pub fifo_len: usize,
    pub spkcache_len: usize,
    pub update_period: usize,
    pub sil_frames_per_spk: usize,
    pub pred_score_threshold: f32,
    pub scores_boost_latest: f32,
    pub sil_threshold: f32,
    pub strong_boost_rate: f32,
    pub weak_boost_rate: f32,
    pub min_pos_scores_rate: f32,
    pub max_index: usize,
}

pub struct Nemotron3Diar {
    pub mel: MelConfig,
    /// Embedded BF16-exact checkpoint window `[win_length]`.
    pub mel_window: Vec<f32>,
    /// Embedded BF16-exact checkpoint mel filterbank `[n_mels * (n_fft/2 + 1)]`.
    pub mel_filters: Vec<f32>,

    pub n_spk: usize,
    /// Samples per encoder / AOSC frame (1280 = 80 ms at 16 kHz).
    pub frame_hop: usize,
    /// Samples per output probability frame (160 = 10 ms at 16 kHz).
    pub output_hop: usize,
    /// Output frames per encoder frame (8).
    pub upsample_factor: usize,
    /// Mel frames stacked per encoder frame (8).
    pub subsampling: usize,

    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub feat_in: usize,
    pub rope_base: f64,
    pub ln_eps: f32,
    pub head_d_model: usize,

    pub pre_encode_proj_w: Weight,
    pub embed_norm: Norm,
    pub blocks: Vec<Block>,
    pub final_norm: Norm,

    pub enc_proj_w: Weight,
    pub enc_proj_b: Weight,
    pub upsample_w: Weight,
    pub upsample_b: Weight,
    pub fc1_w: Weight,
    pub fc1_b: Weight,
    pub spk_head_w: Weight,
    pub spk_head_b: Weight,
    /// Host copy of the learned AOSC silence embedding `[d_model]`.
    pub sil_emb: Vec<f32>,

    /// GGUF-shipped default streaming settings (`very_high_latency`).
    pub stream: StreamParams,
}

/// Activation buffers for one Nemotron-3-Diarization session.
pub struct N3dPlan {
    pub arena: ArenaId,
    /// Longest `[spkcache | fifo | chunk]` sequence the buffers accept.
    pub cap_t: usize,
    /// Longest chunk `T_diar` the pre-encode buffers accept.
    pub cap_diar: usize,
    pub mel_in: Buf,
    pub embs: Buf,
    pub x: Buf,
    pub h: Buf,
    pub qkv: Buf,
    pub qk_in: Buf,
    pub qk_rot: Buf,
    pub att: Buf,
    pub ff: Buf,
    pub rope: Buf,
    pub enc_proj: Buf,
    pub up_cols: Buf,
    pub up_out: Buf,
    pub head_h: Buf,
    pub probs: Buf,
}

/// Precompute NeoX RoPE table `[n_pos][dk]` (`dk/2` cosines then `dk/2` sines).
pub fn rope_table(n_pos: usize, dk: usize, base: f64) -> Vec<f32> {
    let half = dk / 2;
    let mut inv = vec![0.0f64; half];
    for (e, v) in inv.iter_mut().enumerate() {
        *v = base.powf(-((2 * e) as f64) / (dk as f64));
    }
    let mut out = vec![0.0f32; n_pos * dk];
    for pos in 0..n_pos {
        let p = pos as f64;
        for e in 0..half {
            let a = p * inv[e];
            out[pos * dk + e] = a.cos() as f32;
            out[pos * dk + half + e] = a.sin() as f32;
        }
    }
    out
}

impl Nemotron3Diar {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Output frame duration in milliseconds (10 ms for standard 16 kHz / hop 160).
    pub fn output_frame_ms(&self) -> u64 {
        (self.output_hop * 1000 / self.mel.sample_rate) as u64
    }

    /// Resolve streaming operating point for `preset` (card presets).
    pub fn params(&self, preset: Preset) -> StreamParams {
        let mut p = self.stream;
        match preset {
            Preset::Default => {}
            Preset::VeryHigh => {
                p.spkcache_len = 264;
                p.fifo_len = 40;
                p.chunk_len = 340;
                p.right_context = 40;
                p.update_period = 300;
            }
            Preset::Low => {
                p.spkcache_len = 264;
                p.fifo_len = 264;
                p.chunk_len = 9;
                p.right_context = 4;
                p.update_period = 222;
            }
            Preset::VeryLow => {
                p.spkcache_len = 264;
                p.fifo_len = 264;
                p.chunk_len = 6;
                p.right_context = 2;
                p.update_period = 222;
            }
            Preset::UltraLow => {
                p.spkcache_len = 264;
                p.fifo_len = 264;
                p.chunk_len = 3;
                p.right_context = 1;
                p.update_period = 222;
            }
        }
        p
    }

    /// Longest `[spkcache | fifo | chunk]` sequence seen under `p`.
    pub fn max_t(&self, p: &StreamParams) -> usize {
        p.spkcache_len + p.fifo_len + p.left_context + p.chunk_len + p.right_context
    }

    /// Allocate activation buffers and upload the RoPE table for `p`.
    pub fn plan(&self, ops: &mut dyn Ops, p: &StreamParams) -> Result<N3dPlan, EngineError> {
        let cap_diar = (p.left_context + p.chunk_len + p.right_context).max(1);
        let cap_t = self.max_t(p).max(1);
        let d = self.d_model;
        let dk = self.head_dim();
        let fin = self.feat_in * self.subsampling;
        let hd = self.head_d_model;
        let up = self.upsample_factor;
        let cap_hi = cap_t * up;

        let a = ops.arena_create();
        let res = (|| -> Result<N3dPlan, EngineError> {
            let rope = ops.buffer(a, cap_t * dk)?;
            let table = rope_table(cap_t, dk, self.rope_base);
            ops.write(rope, &table)?;
            Ok(N3dPlan {
                arena: a,
                cap_t,
                cap_diar,
                mel_in: ops.buffer(a, cap_diar * fin)?,
                embs: ops.buffer(a, cap_diar * d)?,
                x: ops.buffer(a, cap_t * d)?,
                h: ops.buffer(a, cap_t * d)?,
                qkv: ops.buffer(a, cap_t * 3 * d)?,
                qk_in: ops.buffer(a, cap_t * 2 * d)?,
                qk_rot: ops.buffer(a, cap_t * 2 * d)?,
                att: ops.buffer(a, cap_t * d)?,
                ff: ops.buffer(a, cap_t * self.d_ff)?,
                rope,
                enc_proj: ops.buffer(a, cap_t * hd)?,
                up_cols: ops.buffer(a, cap_t * hd * 3)?,
                up_out: ops.buffer(a, cap_hi * hd)?,
                head_h: ops.buffer(a, cap_hi * hd)?,
                probs: ops.buffer(a, cap_hi * self.n_spk)?,
            })
        })();
        if res.is_err() {
            ops.arena_free(a);
        }
        res
    }

    /// Run one streaming step: feature-stack `mel_chunk` (`[n_mel][feat_in]`),
    /// project via `pre_encode`, concatenate `prev` (`[n_prev][d_model]`, i.e.
    /// `[spkcache | fifo]`), run the RoPE Transformer encoder + subpixel
    /// upsampler + sigmoid speaker head.
    ///
    /// Writes `chunk_embs` (`[t_diar][d_model]`) and high-resolution 10 ms
    /// probabilities `probs_hi` (`[upsample_factor * (n_prev + t_diar)][n_spk]`).
    pub fn forward_step(
        &self,
        ops: &mut dyn Ops,
        plan: &N3dPlan,
        prev: &[f32],
        n_prev: usize,
        mel_chunk: &[f32],
        n_mel: usize,
        chunk_embs: &mut Vec<f32>,
        probs_hi: &mut Vec<f32>,
    ) -> Result<usize, EngineError> {
        let sub = self.subsampling;
        let nm = self.feat_in;
        let fin = sub * nm;
        let d = self.d_model;
        let heads = self.n_heads;
        let dk = self.head_dim();
        let hd = self.head_d_model;
        let up = self.upsample_factor;
        let eps = self.ln_eps;

        let t_diar = (n_mel + sub - 1) / sub;
        let t_cat = n_prev + t_diar;
        if t_diar == 0 || t_diar > plan.cap_diar || t_cat > plan.cap_t {
            return Err(EngineError::Failed(format!(
                "nemotron3_diar: step geometry t_diar={} (max {}), t_cat={} (max {})",
                t_diar, plan.cap_diar, t_cat, plan.cap_t
            )));
        }
        if mel_chunk.len() < n_mel * nm || prev.len() < n_prev * d {
            return Err(EngineError::Failed(String::from("nemotron3_diar: short input slice")));
        }

        // Stack `sub` consecutive mel frames per row, zero-padded to a multiple of `sub`.
        let mut stacked = vec![0.0f32; t_diar * fin];
        stacked[..n_mel * nm].copy_from_slice(&mel_chunk[..n_mel * nm]);
        ops.upload(plan.mel_in, &stacked)?;
        ops.matmul(plan.mel_in, &self.pre_encode_proj_w, None, plan.embs, t_diar, Act::None, 0.0);

        // Assemble [prev | chunk_embs] (no xscale) and apply embed_norm -> plan.x.
        let src_in = if n_prev > 0 {
            ops.upload(plan.h, &prev[..n_prev * d])?;
            ops.copy(plan.embs, plan.h.view(n_prev * d), t_diar * d)?;
            plan.h
        } else {
            plan.embs
        };
        ops.layer_norm(src_in, plan.x, t_cat, d, &self.embed_norm.gamma, &self.embed_norm.beta, eps);

        // Pre-LN RoPE Transformer blocks.
        for b in &self.blocks {
            ops.layer_norm(plan.x, plan.h, t_cat, d, &b.norm1.gamma, &b.norm1.beta, eps);
            ops.matmul(plan.h, &b.attn_qkv_w, None, plan.qkv, t_cat, Act::None, 0.0);
            ops.copy_cols(plan.qkv, plan.qk_in, t_cat, 2 * d, 3 * d, 2 * d, 0);
            ops.rope(plan.qk_in, plan.qk_rot, t_cat, 2 * heads, dk, plan.rope);
            ops.copy_cols(plan.qk_rot, plan.qkv, t_cat, 2 * d, 2 * d, 3 * d, 0);
            ops.attention(plan.qkv, plan.att, t_cat, heads, dk, None);
            ops.matmul(plan.att, &b.attn_out_w, Some(&b.attn_out_b), plan.x, t_cat, Act::None, 1.0);

            ops.layer_norm(plan.x, plan.h, t_cat, d, &b.norm2.gamma, &b.norm2.beta, eps);
            ops.matmul(plan.h, &b.ff_in_w, Some(&b.ff_in_b), plan.ff, t_cat, Act::Gelu, 0.0);
            ops.matmul(plan.ff, &b.ff_out_w, Some(&b.ff_out_b), plan.x, t_cat, Act::None, 1.0);
        }

        // Final norm -> encoder_proj -> Conv1d(k=3, pad=1) subpixel upsample -> head -> sigmoid.
        ops.layer_norm(plan.x, plan.h, t_cat, d, &self.final_norm.gamma, &self.final_norm.beta, eps);
        ops.matmul(plan.h, &self.enc_proj_w, Some(&self.enc_proj_b), plan.enc_proj, t_cat, Act::None, 0.0);
        ops.im2col_k3(plan.enc_proj, plan.up_cols, t_cat, hd, 1);
        ops.matmul(plan.up_cols, &self.upsample_w, Some(&self.upsample_b), plan.up_out, t_cat, Act::None, 0.0);

        let t_hi = t_cat * up;
        ops.activate(plan.up_out, plan.head_h, t_hi * hd, Act::Relu);
        ops.matmul(plan.head_h, &self.fc1_w, Some(&self.fc1_b), plan.up_out, t_hi, Act::Relu, 0.0);
        ops.matmul(plan.up_out, &self.spk_head_w, Some(&self.spk_head_b), plan.probs, t_hi, Act::Sigmoid, 0.0);

        ops.flush()?;
        chunk_embs.resize(t_diar * d, 0.0);
        ops.read(plan.embs, chunk_embs)?;
        probs_hi.resize(t_hi * self.n_spk, 0.0);
        ops.read(plan.probs, probs_hi)?;
        Ok(t_diar)
    }
}

/// Load a Nemotron-3-Diarization matrix weight. Upcasts BF16 weights losslessly
/// to F32 to preserve AOSC boundary scoring precision; other formats use the
/// standard loader path.
fn diar_mat(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, dims: &[u64], rows: usize, cols: usize) -> Result<Weight, String> {
    let i = g.expect(name, dims)?;
    if g.tensors[i].dtype == TYPE_BF16 {
        if let Some(w) = ops.take_cached(rows, cols, DType::F32) {
            return Ok(w);
        }
        let v = gguf::to_f32(g, src, i)?;
        return ops.weight_f32(&v, rows, cols).map_err(|e| format!("{}: {}", name, e));
    }
    mat_from(g, src, ops, name, &[i], rows, cols)
}

/// Load a `nemotron3_diar` GGUF into `ops`.
pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Nemotron3Diar, String> {
    if g.get_str("general.architecture")? != "nemotron3_diar" {
        return Err(String::from("not a nemotron3_diar model"));
    }
    let k = |name: &str| key_usize(g, &format!("stt.nemotron3_diar.{}", name));
    let kf = |name: &str| g.get_f64(&format!("stt.nemotron3_diar.{}", name));

    let n_spk = k("max_speakers")?;
    let frame_hop = k("frame_hop")?;
    let output_hop = k("output_hop")?;
    let upsample_factor = k("upsample_factor")?;

    let n_layers = k("encoder.n_layers")?;
    let d_model = k("encoder.d_model")?;
    let n_heads = k("encoder.n_heads")?;
    let d_ff = k("encoder.d_ff")?;
    let feat_in = k("encoder.feat_in")?;
    let subsampling = k("encoder.subsampling_factor")?;
    let sub_kind = g.get_str("stt.nemotron3_diar.encoder.subsampling")?;
    let rope_base = kf("encoder.rope_base")?;
    let rotary_fraction = kf("encoder.rotary_fraction")? as f32;
    let ln_eps = kf("encoder.layer_norm_eps")? as f32;
    let activation = g.get_str("stt.nemotron3_diar.encoder.activation")?;
    let head_d_model = k("head.d_model")?;

    let n_mels = key_usize(g, "stt.frontend.num_mels")?;
    let sample_rate = key_usize(g, "stt.frontend.sample_rate")?;
    let n_fft = key_usize(g, "stt.frontend.n_fft")?;
    let win_length = key_usize(g, "stt.frontend.win_length")?;
    let hop = key_usize(g, "stt.frontend.hop_length")?;
    let window_kind = g.get_str("stt.frontend.window")?;
    let normalize = match g.get_str("stt.frontend.normalize")? {
        "none" => false,
        "per_feature" => true,
        other => return Err(format!("nemotron3_diar: unsupported mel normalization '{}'", other)),
    };
    let preemph = g.get_f64("stt.frontend.pre_emphasis")? as f32;

    if n_spk == 0 || n_spk > 16 {
        return Err(format!("nemotron3_diar: bad max_speakers {}", n_spk));
    }
    if n_heads == 0 || d_model % n_heads != 0 || (d_model / n_heads) % 2 != 0 {
        return Err(format!("nemotron3_diar: bad encoder d_model={} / n_heads={}", d_model, n_heads));
    }
    if sub_kind != "feature_stacking" || activation != "gelu" || (rotary_fraction - 1.0).abs() > 1e-6 {
        return Err(format!(
            "nemotron3_diar: unsupported encoder config (subsampling={} activation={} rotary_fraction={})",
            sub_kind, activation, rotary_fraction
        ));
    }
    if subsampling == 0 || upsample_factor == 0 || frame_hop != hop * subsampling || output_hop * upsample_factor != frame_hop {
        return Err(format!(
            "nemotron3_diar: inconsistent frame geometry (hop={} sub={} frame_hop={} output_hop={} upsample={})",
            hop, subsampling, frame_hop, output_hop, upsample_factor
        ));
    }
    if feat_in != n_mels {
        return Err(format!("nemotron3_diar: encoder feat_in={} != frontend num_mels={}", feat_in, n_mels));
    }
    if window_kind != "hann_symmetric" && window_kind != "hann" {
        return Err(format!("nemotron3_diar: unsupported frontend window '{}'", window_kind));
    }

    let mel = MelConfig {
        sample_rate,
        n_fft,
        win_length,
        hop,
        n_mels,
        f_min: g.get_f64("stt.frontend.f_min").unwrap_or(0.0),
        f_max: g.get_f64("stt.frontend.f_max").unwrap_or(sample_rate as f64 / 2.0),
        preemph,
        normalize,
    };

    let n_bins = n_fft / 2 + 1;
    let mel_window = host(g, src, "frontend.window", &[win_length as u64])?;
    let mel_filters = host(g, src, "frontend.mel_filterbank", &[n_bins as u64, n_mels as u64])?;

    let d64 = d_model as u64;
    let dff64 = d_ff as u64;
    let hd64 = head_d_model as u64;
    let fin = feat_in * subsampling;

    let pre_encode_proj_w = diar_mat(g, src, ops, "enc.pre_encode.proj.weight", &[fin as u64, d64], d_model, fin)?;
    let embed_norm = norm(g, src, ops, "enc.embed.norm", d_model)?;

    let mut blocks = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let p = format!("enc.blocks.{}", i);
        blocks.push(Block {
            norm1: norm(g, src, ops, &format!("{}.norm_1", p), d_model)?,
            attn_qkv_w: diar_mat(g, src, ops, &format!("{}.attn.qkv.weight", p), &[d64, 3 * d64], 3 * d_model, d_model)?,
            attn_out_w: diar_mat(g, src, ops, &format!("{}.attn.out.weight", p), &[d64, d64], d_model, d_model)?,
            attn_out_b: vecw(g, src, ops, &format!("{}.attn.out.bias", p), d_model)?,
            norm2: norm(g, src, ops, &format!("{}.norm_2", p), d_model)?,
            ff_in_w: diar_mat(g, src, ops, &format!("{}.ff.in.weight", p), &[d64, dff64], d_ff, d_model)?,
            ff_in_b: vecw(g, src, ops, &format!("{}.ff.in.bias", p), d_ff)?,
            ff_out_w: diar_mat(g, src, ops, &format!("{}.ff.out.weight", p), &[dff64, d64], d_model, d_ff)?,
            ff_out_b: vecw(g, src, ops, &format!("{}.ff.out.bias", p), d_model)?,
        });
    }

    let final_norm = norm(g, src, ops, "enc.final_norm", d_model)?;
    let enc_proj_w = diar_mat(g, src, ops, "diar.encoder_proj.weight", &[d64, hd64], head_d_model, d_model)?;
    let enc_proj_b = vecw(g, src, ops, "diar.encoder_proj.bias", head_d_model)?;
    let upsample_w = diar_mat(
        g,
        src,
        ops,
        "diar.upsample.conv.weight",
        &[3, hd64, (head_d_model * upsample_factor) as u64],
        head_d_model * upsample_factor,
        head_d_model * 3,
    )?;
    let upsample_b = vecw(g, src, ops, "diar.upsample.conv.bias", head_d_model * upsample_factor)?;
    let fc1_w = diar_mat(g, src, ops, "diar.fc1.weight", &[hd64, hd64], head_d_model, head_d_model)?;
    let fc1_b = vecw(g, src, ops, "diar.fc1.bias", head_d_model)?;
    let spk_head_w = diar_mat(g, src, ops, "diar.single_spk_head.weight", &[hd64, n_spk as u64], n_spk, head_d_model)?;
    let spk_head_b = vecw(g, src, ops, "diar.single_spk_head.bias", n_spk)?;
    let sil_emb = host(g, src, "diar.sil_emb", &[d64])?;

    let stream = StreamParams {
        chunk_len: k("stream.chunk_len")?,
        left_context: 0,
        right_context: k("stream.chunk_right_context")?,
        fifo_len: k("stream.fifo_len")?,
        spkcache_len: k("stream.spkcache_len")?,
        update_period: k("stream.spkcache_update_period")?,
        sil_frames_per_spk: k("aosc.spkcache_sil_frames_per_spk")?,
        pred_score_threshold: kf("aosc.pred_score_threshold")? as f32,
        scores_boost_latest: kf("aosc.scores_boost_latest")? as f32,
        sil_threshold: kf("aosc.sil_threshold")? as f32,
        strong_boost_rate: kf("aosc.strong_boost_rate")? as f32,
        weak_boost_rate: kf("aosc.weak_boost_rate")? as f32,
        min_pos_scores_rate: kf("aosc.min_pos_scores_rate")? as f32,
        max_index: k("aosc.max_index")?,
    };
    if stream.chunk_len == 0 || stream.spkcache_len < (1 + stream.sil_frames_per_spk) * n_spk {
        return Err(String::from("nemotron3_diar: bad stream settings"));
    }

    Ok(Nemotron3Diar {
        mel,
        mel_window,
        mel_filters,
        n_spk,
        frame_hop,
        output_hop,
        upsample_factor,
        subsampling,
        d_model,
        n_heads,
        d_ff,
        feat_in,
        rope_base,
        ln_eps,
        head_d_model,
        pre_encode_proj_w,
        embed_norm,
        blocks,
        final_norm,
        enc_proj_w,
        enc_proj_b,
        upsample_w,
        upsample_b,
        fc1_w,
        fc1_b,
        spk_head_w,
        spk_head_b,
        sil_emb,
        stream,
    })
}

// ---- Host-side AOSC speaker cache + FIFO ----

/// Scalar port of Sleef's `xlogf_u1` (PyTorch CPU `torch.log`, Boost Software
/// License 1.0, Naoki Shibata and contributors), keeping AOSC boundary score
/// precision aligned with PyTorch's reference evaluation.
fn logf_u10(d: f32) -> f32 {
    #[derive(Clone, Copy)]
    struct F2(f32, f32);

    #[inline(always)]
    fn fmapn(x: f32, y: f32, z: f32) -> f32 {
        x.mul_add(y, -z)
    }
    #[inline(always)]
    fn fmanp(x: f32, y: f32, z: f32) -> f32 {
        (-x).mul_add(y, z)
    }
    #[inline(always)]
    fn dfmul_f2_f(x: F2, y: f32) -> F2 {
        let s = x.0 * y;
        F2(s, x.1.mul_add(y, fmapn(x.0, y, s)))
    }
    #[inline(always)]
    fn dfadd2_f_f(x: f32, y: f32) -> F2 {
        let s = x + y;
        let v = s - x;
        F2(s, (x - (s - v)) + (y - v))
    }
    #[inline(always)]
    fn dfdiv(n: F2, d: F2) -> F2 {
        let t = 1.0f32 / d.0;
        let s = n.0 * t;
        let u = fmapn(t, n.0, s);
        let v = fmanp(d.1, t, fmanp(d.0, t, 1.0));
        F2(s, s.mul_add(v, n.1.mul_add(t, u)))
    }
    #[inline(always)]
    fn dfscale(d: F2, s: f32) -> F2 {
        F2(d.0 * s, d.1 * s)
    }
    #[inline(always)]
    fn dfadd_f2_f2(x: F2, y: F2) -> F2 {
        let s = x.0 + y.0;
        F2(s, (((x.0 - s) + y.0) + x.1) + y.1)
    }
    #[inline(always)]
    fn dfadd_f2_f(x: F2, y: f32) -> F2 {
        let s = x.0 + y;
        F2(s, ((x.0 - s) + y) + x.1)
    }

    let o = d < f32::MIN_POSITIVE;
    let dd = if o { d * ((1u64 << 32) as f32 * (1u64 << 32) as f32) } else { d };
    let mut e = (((dd * (1.0f32 / 0.75f32)).to_bits() as i32 >> 23) & 0xff) - 0x7f;
    let m = f32::from_bits(((dd.to_bits() as i32).wrapping_add((-e) << 23)) as u32);
    if o {
        e -= 64;
    }
    let mut s = dfmul_f2_f(F2(0.69314718246459960938f32, -1.904654323148236017e-09f32), e as f32);
    let x = dfdiv(dfadd2_f_f(-1.0, m), dfadd2_f_f(1.0, m));
    let x2 = x.0 * x.0;
    let mut t = 0.3027294874f32;
    t = t.mul_add(x2, 0.3996108174f32);
    t = t.mul_add(x2, 0.6666694880f32);
    s = dfadd_f2_f2(s, dfscale(x, 2.0));
    s = dfadd_f2_f(s, (x2 * x.0) * t);
    let mut r = s.0 + s.1;
    if dd.is_infinite() && dd > 0.0 {
        r = f32::INFINITY;
    }
    if dd < 0.0 || dd.is_nan() {
        r = f32::NAN;
    }
    if dd == 0.0 {
        r = f32::NEG_INFINITY;
    }
    r
}

/// Top-`k` indices descending by value (NaN before finite, ties to lower index).
fn topk_indices(values: &[f32], k: usize) -> Vec<usize> {
    let k = k.min(values.len());
    let mut pairs: Vec<(f32, usize)> = values.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
    pairs.sort_by(|a, b| match (a.0.is_nan(), b.0.is_nan()) {
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        (true, true) => a.1.cmp(&b.1),
        (false, false) => b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)),
    });
    pairs.truncate(k);
    pairs.into_iter().map(|(_, i)| i).collect()
}

/// Host-side AOSC speaker cache + FIFO state (sync branch, batch 1,
/// `use_learnable_sil_emb = true`).
#[derive(Clone, Debug, PartialEq)]
pub struct StreamState {
    pub d: usize,
    pub n_spk: usize,
    pub spkcache: Vec<f32>,
    pub spkcache_preds: Vec<f32>,
    pub fifo: Vec<f32>,
    pub fifo_preds: Vec<f32>,
    pub compressed: bool,
    pub compress_count: u64,
}

impl StreamState {
    pub fn new(d: usize, n_spk: usize) -> StreamState {
        StreamState {
            d,
            n_spk,
            spkcache: Vec::new(),
            spkcache_preds: Vec::new(),
            fifo: Vec::new(),
            fifo_preds: Vec::new(),
            compressed: false,
            compress_count: 0,
        }
    }

    pub fn spkcache_frames(&self) -> usize {
        self.spkcache.len() / self.d
    }

    pub fn fifo_frames(&self) -> usize {
        self.fifo.len() / self.d
    }

    /// Assemble `[spkcache | fifo]` (unscaled) for `forward_step`.
    pub fn assemble_prev(&self, out: &mut Vec<f32>) -> usize {
        out.clear();
        out.extend_from_slice(&self.spkcache);
        out.extend_from_slice(&self.fifo);
        self.spkcache_frames() + self.fifo_frames()
    }

    /// NeMo `streaming_update` (sync branch, `use_learnable_sil_emb = true`).
    /// `preds80` is the x8 average-pooled prediction over `[spkcache | fifo | chunk]`
    /// (`[T_cat][n_spk]`); `chunk_embs` is the chunk's `pre_encode` output (`[T_diar][d]`).
    pub fn update(&mut self, p: &StreamParams, chunk_embs: &[f32], preds80: &[f32], lc: usize, rc: usize, sil_emb: &[f32]) {
        let d = self.d;
        let ns = self.n_spk;
        let s = self.spkcache_frames();
        let f = self.fifo_frames();
        let t_diar = chunk_embs.len() / d;
        let c = t_diar - lc - rc;

        self.fifo_preds = preds80[s * ns..(s + f) * ns].to_vec();
        self.fifo.extend_from_slice(&chunk_embs[lc * d..(lc + c) * d]);
        self.fifo_preds.extend_from_slice(&preds80[(s + f + lc) * ns..(s + f + lc + c) * ns]);

        if f + c > p.fifo_len {
            let mut pop = p.update_period;
            let overflow = (f + c) - p.fifo_len;
            if overflow > pop {
                pop = overflow;
            }
            if pop > f + c {
                pop = f + c;
            }
            let pop_embs = self.fifo[..pop * d].to_vec();
            let pop_preds = self.fifo_preds[..pop * ns].to_vec();
            self.fifo.drain(..pop * d);
            self.fifo_preds.drain(..pop * ns);

            self.spkcache.extend_from_slice(&pop_embs);
            if self.compressed {
                self.spkcache_preds.extend_from_slice(&pop_preds);
            } else {
                let mut fresh = preds80[..s * ns].to_vec();
                fresh.extend_from_slice(&pop_preds);
                self.spkcache_preds = fresh;
            }
            if self.spkcache_frames() > p.spkcache_len {
                self.compress(p, sil_emb);
                self.compressed = true;
            }
        }
    }

    fn compress(&mut self, p: &StreamParams, sil_emb: &[f32]) {
        let d = self.d;
        let ns = self.n_spk;
        let n = self.spkcache_frames();
        let l = p.spkcache_len;
        let sil = p.sil_frames_per_spk;

        let per_spk = l / ns - sil;
        let strong = (per_spk as f32 * p.strong_boost_rate).floor() as usize;
        let weak = (per_spk as f32 * p.weak_boost_rate).floor() as usize;
        let min_pos = (per_spk as f32 * p.min_pos_scores_rate).floor() as usize;

        let preds = &self.spkcache_preds;
        let thr = p.pred_score_threshold;
        let log_half = (0.5f64).ln() as f32;

        // _get_log_pred_scores with ATen's 4-accumulator reduction order.
        let mut scores = vec![0.0f32; n * ns];
        let mut l1 = vec![0.0f32; ns];
        for i in 0..n {
            let mut acc = [0.0f32; 4];
            for s in 0..ns {
                let pr = preds[i * ns + s];
                let v = logf_u10((1.0 - pr).max(thr));
                l1[s] = v;
                acc[s % 4] += v;
            }
            let l1sum = ((acc[0] + acc[1]) + acc[2]) + acc[3];
            for s in 0..ns {
                let pr = preds[i * ns + s];
                let lp = logf_u10(pr.max(thr));
                scores[i * ns + s] = ((lp - l1[s]) + l1sum) - log_half;
            }
        }

        // _disable_low_scores.
        for i in 0..n {
            for s in 0..ns {
                let idx = i * ns + s;
                if !(preds[idx] > 0.5) {
                    scores[idx] = f32::NEG_INFINITY;
                }
            }
        }
        for s in 0..ns {
            let mut pos_count = 0usize;
            for i in 0..n {
                if scores[i * ns + s] > 0.0 {
                    pos_count += 1;
                }
            }
            if pos_count >= min_pos {
                for i in 0..n {
                    let idx = i * ns + s;
                    if preds[idx] > 0.5 && !(scores[idx] > 0.0) {
                        scores[idx] = f32::NEG_INFINITY;
                    }
                }
            }
        }

        if p.scores_boost_latest > 0.0 {
            for i in l..n {
                for s in 0..ns {
                    scores[i * ns + s] += p.scores_boost_latest;
                }
            }
        }

        // _boost_topk_scores (strong scale=2, weak scale=1).
        boost_topk_scores(&mut scores, n, ns, strong, 2.0);
        boost_topk_scores(&mut scores, n, ns, weak, 1.0);

        // Append `sil` +inf pad frames per speaker.
        let n_frames = n + sil;
        let m = ns * n_frames;
        let mut flat = vec![0.0f32; m];
        for s in 0..ns {
            for i in 0..n_frames {
                flat[s * n_frames + i] = if i < n { scores[i * ns + s] } else { f32::INFINITY };
            }
        }

        let kk = l.min(m);
        let sel = topk_indices(&flat, kk);
        let mut picks = vec![p.max_index; l];
        for j in 0..kk {
            let f = sel[j];
            picks[j] = if flat[f] == f32::NEG_INFINITY { p.max_index } else { f };
        }
        picks.sort_unstable();

        let mut new_emb = Vec::with_capacity(l * d);
        let mut new_preds = Vec::with_capacity(l * ns);
        for &idx in &picks {
            let mut disabled = idx == p.max_index;
            let f = idx % n_frames;
            if !disabled && f >= n {
                disabled = true;
            }
            if disabled {
                new_emb.extend_from_slice(&sil_emb[..d]);
                new_preds.extend(std::iter::repeat_n(0.0f32, ns));
            } else {
                new_emb.extend_from_slice(&self.spkcache[f * d..(f + 1) * d]);
                new_preds.extend_from_slice(&self.spkcache_preds[f * ns..(f + 1) * ns]);
            }
        }

        self.spkcache = new_emb;
        self.spkcache_preds = new_preds;
        self.compress_count += 1;
    }
}

fn boost_topk_scores(scores: &mut [f32], n: usize, n_spk: usize, k: usize, scale: f32) {
    if k == 0 {
        return;
    }
    let delta = scale * (0.5f32).ln();
    let mut col = vec![0.0f32; n];
    for s in 0..n_spk {
        for i in 0..n {
            col[i] = scores[i * n_spk + s];
        }
        for i in topk_indices(&col, k.min(n)) {
            scores[i * n_spk + s] -= delta;
        }
    }
}

/// Average-pool high-resolution `[t_cat * up][n_spk]` probabilities into
/// `[t_cat][n_spk]` encoder-rate probabilities.
pub fn pool_preds(hi: &[f32], t_cat: usize, up: usize, n_spk: usize, out: &mut Vec<f32>) {
    out.resize(t_cat * n_spk, 0.0);
    let inv = 1.0 / (up as f32);
    for t in 0..t_cat {
        for s in 0..n_spk {
            let mut acc = 0.0f32;
            for j in 0..up {
                acc += hi[(t * up + j) * n_spk + s];
            }
            out[t * n_spk + s] = acc * inv;
        }
    }
}

// ---- Streaming driver producing voxasr_core::diarize::{Turn, Update} ----

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub mode: Mode,
    pub params: StreamParams,
    pub threshold: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Open {
    start: u64,
    sum: f64,
    n: u64,
}

/// Push-audio streaming driver for [`Nemotron3Diar`].
#[derive(Clone, Debug, PartialEq)]
pub struct Stream {
    pub cfg: Config,
    model_id: u64,
    n_spk: usize,
    d: usize,
    n_mels: usize,
    hop: usize,
    output_hop: usize,
    half: usize,
    sub: usize,
    upsample: usize,
    sample_rate: usize,
    n_samples: u64,
    prev: Option<f32>,
    x: Vec<f64>,
    x_base: u64,
    mel: Vec<f32>,
    mel_base: u64,
    stt: u64,
    state: StreamState,
    frames_out: u64,
    open: Vec<Option<Open>>,
    flushed: bool,
}

const MAGIC: &[u8; 4] = b"VXN3";
pub const SNAPSHOT_VERSION: u32 = 1;

impl Stream {
    pub fn new(model: &Nemotron3Diar, cfg: Config, model_id: u64) -> Stream {
        Stream {
            cfg,
            model_id,
            n_spk: model.n_spk,
            d: model.d_model,
            n_mels: model.mel.n_mels,
            hop: model.mel.hop,
            output_hop: model.output_hop,
            half: model.mel.n_fft / 2,
            sub: model.subsampling,
            upsample: model.upsample_factor,
            sample_rate: model.mel.sample_rate,
            n_samples: 0,
            prev: None,
            x: Vec::new(),
            x_base: 0,
            mel: Vec::new(),
            mel_base: 0,
            stt: 0,
            state: StreamState::new(model.d_model, model.n_spk),
            frames_out: 0,
            open: vec![None; model.n_spk],
            flushed: false,
        }
    }

    pub fn reset(&mut self) {
        *self = self.clone_empty();
    }

    fn clone_empty(&self) -> Stream {
        Stream {
            cfg: self.cfg,
            model_id: self.model_id,
            n_spk: self.n_spk,
            d: self.d,
            n_mels: self.n_mels,
            hop: self.hop,
            output_hop: self.output_hop,
            half: self.half,
            sub: self.sub,
            upsample: self.upsample,
            sample_rate: self.sample_rate,
            n_samples: 0,
            prev: None,
            x: Vec::new(),
            x_base: 0,
            mel: Vec::new(),
            mel_base: 0,
            stt: 0,
            state: StreamState::new(self.d, self.n_spk),
            frames_out: 0,
            open: vec![None; self.n_spk],
            flushed: false,
        }
    }

    pub fn frame_ms(&self) -> u64 {
        (self.output_hop * 1000 / self.sample_rate) as u64
    }

    fn frame_to_ms(&self, frame: u64) -> i64 {
        ((frame as u128 * self.output_hop as u128 * 1000) / self.sample_rate as u128) as i64
    }

    pub fn committed_ms(&self) -> i64 {
        self.frame_to_ms(self.frames_out)
    }

    pub fn samples_fed(&self) -> u64 {
        self.n_samples
    }

    pub fn n_spk(&self) -> usize {
        self.n_spk
    }

    pub fn state(&self) -> &StreamState {
        &self.state
    }

    fn mel_end(&self) -> u64 {
        self.mel_base + (self.mel.len() / self.n_mels) as u64
    }

    fn avail(&self) -> u64 {
        let n = self.n_samples;
        let half = self.half as u64;
        if n < half {
            0
        } else {
            ((n - half) / self.hop as u64 + 1).min(n / self.hop as u64)
        }
    }

    fn extend_mel(&mut self, fe: &Frontend, upto: u64, n_total: usize, par: &dyn Parallel) {
        let from = self.mel_end();
        if upto <= from {
            return;
        }
        let k = (upto - from) as usize;
        let at = self.mel.len();
        self.mel.resize(at + k * self.n_mels, 0.0);
        fe.compute_range(&self.x, self.x_base as usize, n_total, from as usize, k, &mut self.mel[at..], par);
    }

    fn prune(&mut self) {
        let next = self.mel_end();
        let keep_x = (next * self.hop as u64).saturating_sub(self.half as u64);
        if keep_x > self.x_base {
            let cut = ((keep_x - self.x_base) as usize).min(self.x.len());
            self.x.drain(..cut);
            self.x_base += cut as u64;
        }
        let lc = (self.cfg.params.left_context * self.sub) as u64;
        let keep_mel = self.stt.saturating_sub(lc);
        if keep_mel > self.mel_base {
            let cut = ((keep_mel - self.mel_base) as usize).min(self.mel.len() / self.n_mels);
            self.mel.drain(..cut * self.n_mels);
            self.mel_base += cut as u64;
        }
    }

    /// Feed mono PCM in `[-1, 1]` at the model's sample rate (16 kHz).
    pub fn feed(
        &mut self,
        model: &Nemotron3Diar,
        fe: &Frontend,
        ops: &mut dyn Ops,
        plan: &N3dPlan,
        par: &dyn Parallel,
        pcm: &[f32],
    ) -> Result<Update, EngineError> {
        if self.flushed {
            return Err(EngineError::Failed(String::from("diarize: the stream was flushed; reset it first")));
        }
        let p = self.cfg.params;
        let sub = self.sub as u64;
        let full = p.chunk_len as u64 * sub;
        let rc = p.right_context as u64 * sub;
        let mut up = Update { first_frame: self.frames_out, ..Update::default() };
        let piece = (full as usize * self.hop).max(1);
        let mut avail = self.avail();
        for part in pcm.chunks(piece) {
            fe.preemphasize(part, self.prev, &mut self.x);
            if let Some(&last) = part.last() {
                self.prev = Some(last);
            }
            self.n_samples += part.len() as u64;
            avail = self.avail();
            self.extend_mel(fe, avail, usize::MAX, par);
            while self.stt + full + rc <= avail {
                let (stt, end) = (self.stt, self.stt + full);
                self.run_chunk(model, ops, plan, stt, end, rc, &mut up)?;
            }
            self.prune();
        }
        if let Mode::OnFeed { min_chunk } = self.cfg.mode {
            if avail >= self.stt + rc {
                let frames = (avail - rc - self.stt) / sub;
                if frames > 0 && frames >= min_chunk as u64 {
                    let (stt, end) = (self.stt, self.stt + frames * sub);
                    self.run_chunk(model, ops, plan, stt, end, rc, &mut up)?;
                }
            }
        }
        self.prune();
        self.close_pieces(&mut up);
        up.committed_ms = self.committed_ms();
        Ok(up)
    }

    /// End of audio: flush remaining frames identically to offline inference
    /// and close every open turn.
    pub fn flush(&mut self, model: &Nemotron3Diar, fe: &Frontend, ops: &mut dyn Ops, plan: &N3dPlan, par: &dyn Parallel) -> Result<Update, EngineError> {
        let mut up = Update { first_frame: self.frames_out, ..Update::default() };
        if self.flushed {
            up.committed_ms = self.committed_ms();
            return Ok(up);
        }
        let n = self.n_samples as usize;
        // NeMo get_seq_len: floor(n / hop) valid mel frames.
        let total = fe.n_frames(n) as u64;
        self.extend_mel(fe, total, n, par);
        let p = self.cfg.params;
        let sub = self.sub as u64;
        while self.stt < total {
            let stt = self.stt;
            let end = (stt + p.chunk_len as u64 * sub).min(total);
            let ro = (p.right_context as u64 * sub).min(total - end);
            self.run_chunk(model, ops, plan, stt, end, ro, &mut up)?;
        }
        self.flushed = true;
        let end = self.frames_out;
        for k in 0..self.n_spk {
            if let Some(o) = self.open[k].take() {
                up.turns.push(self.turn(o, end, k, false));
            }
        }
        up.turns.sort_by_key(|t| (t.t0_ms, t.slot));
        up.committed_ms = self.committed_ms();
        Ok(up)
    }

    fn run_chunk(
        &mut self,
        model: &Nemotron3Diar,
        ops: &mut dyn Ops,
        plan: &N3dPlan,
        stt: u64,
        end: u64,
        ro: u64,
        up: &mut Update,
    ) -> Result<(), EngineError> {
        let p = self.cfg.params;
        let sub = self.sub as u64;
        let lo = (p.left_context as u64 * sub).min(stt);
        let a = stt - lo;
        let b = end + ro;
        if a < self.mel_base || b > self.mel_end() {
            return Err(EngineError::Failed(String::from("diarize: mel frames missing")));
        }
        let n_mel = (b - a) as usize;
        let off = (a - self.mel_base) as usize * self.n_mels;
        let lc = ((lo + sub / 2) / sub) as usize;
        let rc = ((ro + sub - 1) / sub) as usize;

        let mut prev_embs = Vec::new();
        let n_prev = self.state.assemble_prev(&mut prev_embs);
        let s0 = self.state.spkcache_frames();
        let f0 = self.state.fifo_frames();

        let mut chunk_embs = Vec::new();
        let mut probs_hi = Vec::new();
        let t_diar = model.forward_step(ops, plan, &prev_embs, n_prev, &self.mel[off..off + n_mel * self.n_mels], n_mel, &mut chunk_embs, &mut probs_hi)?;

        let t_cat = n_prev + t_diar;
        let mut pooled = Vec::new();
        pool_preds(&probs_hi, t_cat, self.upsample, self.n_spk, &mut pooled);

        let c = t_diar - lc - rc;
        self.state.update(&p, &chunk_embs, &pooled, lc, rc, &model.sil_emb);

        // Slice this chunk's 10 ms probabilities and clamp to valid output frames
        // (matching NeMo `total_preds[:, :feat_len]` on partial final chunks).
        let hi_off = (s0 + f0 + lc) * self.upsample * self.n_spk;
        let target_out = (end * self.upsample as u64) / sub;
        let emit_frames = (c * self.upsample).min(target_out.saturating_sub(self.frames_out) as usize);
        let chunk_probs = &probs_hi[hi_off..hi_off + emit_frames * self.n_spk];

        self.stt = end;
        self.commit(chunk_probs, up);
        Ok(())
    }

    fn turn(&self, o: Open, end: u64, slot: usize, open: bool) -> Turn {
        Turn {
            t0_ms: self.frame_to_ms(o.start),
            t1_ms: self.frame_to_ms(end),
            slot: slot as u32,
            p: (o.sum / o.n.max(1) as f64) as f32,
            open,
        }
    }

    fn commit(&mut self, probs: &[f32], up: &mut Update) {
        let ns = self.n_spk;
        let frames = probs.len() / ns;
        for i in 0..frames {
            let f = self.frames_out + i as u64;
            for k in 0..ns {
                let v = probs[i * ns + k];
                if v > self.cfg.threshold {
                    match &mut self.open[k] {
                        Some(o) => {
                            o.sum += v as f64;
                            o.n += 1;
                        }
                        None => self.open[k] = Some(Open { start: f, sum: v as f64, n: 1 }),
                    }
                } else if let Some(o) = self.open[k].take() {
                    up.turns.push(self.turn(o, f, k, false));
                }
            }
        }
        self.frames_out += frames as u64;
        up.probs.extend_from_slice(probs);
    }

    fn close_pieces(&mut self, up: &mut Update) {
        let end = self.frames_out;
        for k in 0..self.n_spk {
            if let Some(o) = self.open[k] {
                up.turns.push(self.turn(o, end, k, true));
            }
        }
        up.turns.sort_by_key(|t| (t.t0_ms, t.slot));
    }

    pub fn snapshot(&self) -> Vec<u8> {
        let mut w = Vec::with_capacity(1 << 20);
        w.extend_from_slice(MAGIC);
        put_u32(&mut w, SNAPSHOT_VERSION);
        put_u64(&mut w, self.model_id);
        put_cfg(&mut w, &self.cfg);
        put_u64(&mut w, self.n_spk as u64);
        put_u64(&mut w, self.d as u64);
        put_u64(&mut w, self.n_samples);
        match self.prev {
            Some(v) => {
                w.push(1);
                put_u32(&mut w, v.to_bits());
            }
            None => {
                w.push(0);
                put_u32(&mut w, 0);
            }
        }
        put_u64(&mut w, self.x_base);
        put_u64(&mut w, self.x.len() as u64);
        for &v in &self.x {
            put_u64(&mut w, v.to_bits());
        }
        put_u64(&mut w, self.mel_base);
        put_f32s(&mut w, &self.mel);
        put_u64(&mut w, self.stt);
        put_u64(&mut w, self.frames_out);
        w.push(self.flushed as u8);
        let s = &self.state;
        put_f32s(&mut w, &s.spkcache);
        put_f32s(&mut w, &s.spkcache_preds);
        put_f32s(&mut w, &s.fifo);
        put_f32s(&mut w, &s.fifo_preds);
        w.push(s.compressed as u8);
        put_u64(&mut w, s.compress_count);
        for o in &self.open {
            match o {
                Some(o) => {
                    w.push(1);
                    put_u64(&mut w, o.start);
                    put_u64(&mut w, o.sum.to_bits());
                    put_u64(&mut w, o.n);
                }
                None => w.push(0),
            }
        }
        w
    }

    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut r = Reader { b: bytes, at: 0 };
        if r.take(4)? != MAGIC {
            return Err(String::from("not a nemotron3_diar snapshot"));
        }
        let v = r.u32()?;
        if v != SNAPSHOT_VERSION {
            return Err(format!("snapshot version {} (this build reads {})", v, SNAPSHOT_VERSION));
        }
        if r.u64()? != self.model_id {
            return Err(String::from("snapshot was taken with a different model"));
        }
        let cfg = get_cfg(&mut r)?;
        if cfg != self.cfg {
            return Err(String::from("snapshot was taken with different diarizer settings"));
        }
        if r.u64()? != self.n_spk as u64 || r.u64()? != self.d as u64 {
            return Err(String::from("snapshot shape does not match the model"));
        }
        let mut s = self.clone_empty();
        s.n_samples = r.u64()?;
        let has_prev = r.take(1)?[0] == 1;
        let pv = f32::from_bits(r.u32()?);
        s.prev = if has_prev { Some(pv) } else { None };
        s.x_base = r.u64()?;
        let nx = r.u64()? as usize;
        if nx > bytes.len() / 8 {
            return Err(String::from("snapshot truncated"));
        }
        s.x = Vec::with_capacity(nx);
        for _ in 0..nx {
            s.x.push(f64::from_bits(r.u64()?));
        }
        s.mel_base = r.u64()?;
        s.mel = r.f32s()?;
        s.stt = r.u64()?;
        s.frames_out = r.u64()?;
        s.flushed = r.take(1)?[0] == 1;
        s.state.spkcache = r.f32s()?;
        s.state.spkcache_preds = r.f32s()?;
        s.state.fifo = r.f32s()?;
        s.state.fifo_preds = r.f32s()?;
        s.state.compressed = r.take(1)?[0] == 1;
        s.state.compress_count = r.u64()?;
        for k in 0..s.n_spk {
            s.open[k] = if r.take(1)?[0] == 1 {
                Some(Open { start: r.u64()?, sum: f64::from_bits(r.u64()?), n: r.u64()? })
            } else {
                None
            };
        }
        if r.at != bytes.len() || s.mel.len() % s.n_mels != 0 || s.state.spkcache.len() % s.d != 0 || s.state.fifo.len() % s.d != 0 {
            return Err(String::from("snapshot is malformed"));
        }
        *self = s;
        Ok(())
    }
}

fn put_u32(w: &mut Vec<u8>, v: u32) {
    w.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(w: &mut Vec<u8>, v: u64) {
    w.extend_from_slice(&v.to_le_bytes());
}

fn put_f32s(w: &mut Vec<u8>, v: &[f32]) {
    put_u64(w, v.len() as u64);
    for &x in v {
        put_u32(w, x.to_bits());
    }
}

fn put_cfg(w: &mut Vec<u8>, c: &Config) {
    match c.mode {
        Mode::OnFeed { min_chunk } => {
            put_u32(w, 1);
            put_u64(w, min_chunk as u64);
        }
        Mode::FixedGrid => {
            put_u32(w, 2);
            put_u64(w, 0);
        }
    }
    put_u32(w, c.threshold.to_bits());
    let p = &c.params;
    for v in [p.chunk_len, p.left_context, p.right_context, p.fifo_len, p.spkcache_len, p.update_period, p.sil_frames_per_spk, p.max_index] {
        put_u64(w, v as u64);
    }
    for v in [p.pred_score_threshold, p.scores_boost_latest, p.sil_threshold, p.strong_boost_rate, p.weak_boost_rate, p.min_pos_scores_rate] {
        put_u32(w, v.to_bits());
    }
}

fn get_cfg(r: &mut Reader) -> Result<Config, String> {
    let tag = r.u32()?;
    let mc = r.u64()? as usize;
    let mode = match tag {
        1 => Mode::OnFeed { min_chunk: mc },
        2 => Mode::FixedGrid,
        _ => return Err(String::from("snapshot has an unknown mode")),
    };
    let threshold = f32::from_bits(r.u32()?);
    let mut u = [0usize; 8];
    for v in u.iter_mut() {
        *v = r.u64()? as usize;
    }
    let mut f = [0f32; 6];
    for v in f.iter_mut() {
        *v = f32::from_bits(r.u32()?);
    }
    Ok(Config {
        mode,
        threshold,
        params: StreamParams {
            chunk_len: u[0],
            left_context: u[1],
            right_context: u[2],
            fifo_len: u[3],
            spkcache_len: u[4],
            update_period: u[5],
            sil_frames_per_spk: u[6],
            max_index: u[7],
            pred_score_threshold: f[0],
            scores_boost_latest: f[1],
            sil_threshold: f[2],
            strong_boost_rate: f[3],
            weak_boost_rate: f[4],
            min_pos_scores_rate: f[5],
        },
    })
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.at + n > self.b.len() {
            return Err(String::from("snapshot truncated"));
        }
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }
    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u64()? as usize;
        if n > self.b.len() / 4 {
            return Err(String::from("snapshot truncated"));
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(f32::from_bits(self.u32()?));
        }
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{CpuLoader, CpuOps};
    use crate::gguf::{self, MemSource, TYPE_BF16, TYPE_F16, TYPE_F32};
    use crate::kernels::{f32_to_f16, PORTABLE};
    use crate::par::Serial;
    use std::sync::Arc;

    /// Synthetic GGUF v3 builder for unit tests.
    struct GgufBuilder {
        kvs: Vec<(String, u32, Vec<u8>)>,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }

    impl GgufBuilder {
        fn new() -> Self {
            Self { kvs: Vec::new(), tensors: Vec::new() }
        }
        fn kv_str(&mut self, k: &str, v: &str) {
            let mut b = Vec::new();
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
            self.kvs.push((k.to_string(), 8, b));
        }
        fn kv_u32(&mut self, k: &str, v: u32) {
            self.kvs.push((k.to_string(), 4, v.to_le_bytes().to_vec()));
        }
        fn kv_f32(&mut self, k: &str, v: f32) {
            self.kvs.push((k.to_string(), 6, v.to_le_bytes().to_vec()));
        }
        fn add_f32(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for &x in data {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), TYPE_F32, bytes));
        }
        fn add_bf16(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            let mut bytes = Vec::with_capacity(data.len() * 2);
            for &x in data {
                let b16 = (x.to_bits() >> 16) as u16;
                bytes.extend_from_slice(&b16.to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), TYPE_BF16, bytes));
        }
        fn add_f16(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            let mut bytes = Vec::with_capacity(data.len() * 2);
            for &x in data {
                bytes.extend_from_slice(&f32_to_f16(x).to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), TYPE_F16, bytes));
        }
        fn finish(self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
            for (k, ty, v) in &self.kvs {
                out.extend_from_slice(&(k.len() as u64).to_le_bytes());
                out.extend_from_slice(k.as_bytes());
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(v);
            }
            let mut data = Vec::new();
            for (name, dims, dtype, raw) in &self.tensors {
                while data.len() % 32 != 0 {
                    data.push(0);
                }
                let off = data.len() as u64;
                data.extend_from_slice(raw);
                out.extend_from_slice(&(name.len() as u64).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&dtype.to_le_bytes());
                out.extend_from_slice(&off.to_le_bytes());
            }
            while out.len() % 32 != 0 {
                out.push(0);
            }
            out.extend_from_slice(&data);
            out
        }
    }

    fn det_vals(seed: u32, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (((s >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// Build a small but structurally faithful 8-speaker Nemotron-3-Diarization
    /// GGUF with BF16 linear weights, F16 upsample conv, and F32 norms/biases.
    pub(crate) fn synthetic_gguf(n_layers: usize, d: usize, heads: usize, d_ff: usize, hd: usize) -> Vec<u8> {
        let n_mels = 16usize;
        let sub = 8usize;
        let up = 8usize;
        let n_spk = 8usize;
        let n_fft = 64usize;
        let win_len = 48usize;
        let hop = 160usize;
        let sr = 16000usize;
        let n_bins = n_fft / 2 + 1;
        let fin = n_mels * sub;

        let mut b = GgufBuilder::new();
        b.kv_str("general.architecture", "nemotron3_diar");
        b.kv_u32("stt.nemotron3_diar.max_speakers", n_spk as u32);
        b.kv_u32("stt.nemotron3_diar.frame_hop", (hop * sub) as u32);
        b.kv_u32("stt.nemotron3_diar.output_hop", hop as u32);
        b.kv_u32("stt.nemotron3_diar.upsample_factor", up as u32);

        b.kv_u32("stt.nemotron3_diar.encoder.n_layers", n_layers as u32);
        b.kv_u32("stt.nemotron3_diar.encoder.d_model", d as u32);
        b.kv_u32("stt.nemotron3_diar.encoder.n_heads", heads as u32);
        b.kv_u32("stt.nemotron3_diar.encoder.d_ff", d_ff as u32);
        b.kv_u32("stt.nemotron3_diar.encoder.feat_in", n_mels as u32);
        b.kv_u32("stt.nemotron3_diar.encoder.subsampling_factor", sub as u32);
        b.kv_str("stt.nemotron3_diar.encoder.subsampling", "feature_stacking");
        b.kv_f32("stt.nemotron3_diar.encoder.rope_base", 10000.0);
        b.kv_f32("stt.nemotron3_diar.encoder.rotary_fraction", 1.0);
        b.kv_f32("stt.nemotron3_diar.encoder.layer_norm_eps", 1e-5);
        b.kv_str("stt.nemotron3_diar.encoder.activation", "gelu");
        b.kv_u32("stt.nemotron3_diar.head.d_model", hd as u32);

        b.kv_u32("stt.nemotron3_diar.aosc.spkcache_sil_frames_per_spk", 1);
        b.kv_f32("stt.nemotron3_diar.aosc.pred_score_threshold", 0.25);
        b.kv_f32("stt.nemotron3_diar.aosc.scores_boost_latest", 0.05);
        b.kv_f32("stt.nemotron3_diar.aosc.sil_threshold", 0.2);
        b.kv_f32("stt.nemotron3_diar.aosc.strong_boost_rate", 0.75);
        b.kv_f32("stt.nemotron3_diar.aosc.weak_boost_rate", 1.5);
        b.kv_f32("stt.nemotron3_diar.aosc.min_pos_scores_rate", 0.5);
        b.kv_u32("stt.nemotron3_diar.aosc.max_index", 99999);

        // Small cache/chunk so multi-chunk + AOSC compression runs fast in tests.
        b.kv_u32("stt.nemotron3_diar.stream.spkcache_len", 24);
        b.kv_u32("stt.nemotron3_diar.stream.fifo_len", 8);
        b.kv_u32("stt.nemotron3_diar.stream.chunk_len", 6);
        b.kv_u32("stt.nemotron3_diar.stream.chunk_right_context", 2);
        b.kv_u32("stt.nemotron3_diar.stream.spkcache_update_period", 6);

        b.kv_u32("stt.frontend.num_mels", n_mels as u32);
        b.kv_u32("stt.frontend.sample_rate", sr as u32);
        b.kv_u32("stt.frontend.n_fft", n_fft as u32);
        b.kv_u32("stt.frontend.win_length", win_len as u32);
        b.kv_u32("stt.frontend.hop_length", hop as u32);
        b.kv_str("stt.frontend.window", "hann_symmetric");
        b.kv_str("stt.frontend.normalize", "none");
        b.kv_f32("stt.frontend.dither", 0.0);
        b.kv_f32("stt.frontend.pre_emphasis", 0.97);

        let win: Vec<f32> = (0..win_len)
            .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (win_len - 1) as f64).cos()) as f32)
            .collect();
        let mut fb = vec![0.0f32; n_mels * n_bins];
        for m in 0..n_mels {
            let bin = ((m + 1) * (n_bins - 1)) / (n_mels + 1);
            fb[m * n_bins + bin] = 1.0;
        }
        b.add_f32("frontend.window", &[win_len as u64], &win);
        b.add_f32("frontend.mel_filterbank", &[n_bins as u64, n_mels as u64], &fb);

        b.add_bf16("enc.pre_encode.proj.weight", &[fin as u64, d as u64], &det_vals(10, d * fin, 0.08));
        b.add_f32("enc.embed.norm.weight", &[d as u64], &vec![1.0; d]);
        b.add_f32("enc.embed.norm.bias", &[d as u64], &vec![0.0; d]);

        for i in 0..n_layers {
            let p = format!("enc.blocks.{}", i);
            let s = (i as u32 + 1) * 100;
            b.add_f32(&format!("{}.norm_1.weight", p), &[d as u64], &vec![1.0; d]);
            b.add_f32(&format!("{}.norm_1.bias", p), &[d as u64], &vec![0.0; d]);
            b.add_bf16(&format!("{}.attn.qkv.weight", p), &[d as u64, (3 * d) as u64], &det_vals(s + 1, 3 * d * d, 0.08));
            b.add_bf16(&format!("{}.attn.out.weight", p), &[d as u64, d as u64], &det_vals(s + 2, d * d, 0.08));
            b.add_f32(&format!("{}.attn.out.bias", p), &[d as u64], &det_vals(s + 3, d, 0.02));
            b.add_f32(&format!("{}.norm_2.weight", p), &[d as u64], &vec![1.0; d]);
            b.add_f32(&format!("{}.norm_2.bias", p), &[d as u64], &vec![0.0; d]);
            b.add_bf16(&format!("{}.ff.in.weight", p), &[d as u64, d_ff as u64], &det_vals(s + 4, d_ff * d, 0.08));
            b.add_f32(&format!("{}.ff.in.bias", p), &[d_ff as u64], &det_vals(s + 5, d_ff, 0.02));
            b.add_bf16(&format!("{}.ff.out.weight", p), &[d_ff as u64, d as u64], &det_vals(s + 6, d * d_ff, 0.08));
            b.add_f32(&format!("{}.ff.out.bias", p), &[d as u64], &det_vals(s + 7, d, 0.02));
        }

        b.add_f32("enc.final_norm.weight", &[d as u64], &vec![1.0; d]);
        b.add_f32("enc.final_norm.bias", &[d as u64], &vec![0.0; d]);

        b.add_bf16("diar.encoder_proj.weight", &[d as u64, hd as u64], &det_vals(900, hd * d, 0.08));
        b.add_f32("diar.encoder_proj.bias", &[hd as u64], &det_vals(901, hd, 0.02));
        b.add_f16("diar.upsample.conv.weight", &[3, hd as u64, (hd * up) as u64], &det_vals(902, hd * up * hd * 3, 0.08));
        b.add_f32("diar.upsample.conv.bias", &[(hd * up) as u64], &det_vals(903, hd * up, 0.02));
        b.add_bf16("diar.fc1.weight", &[hd as u64, hd as u64], &det_vals(904, hd * hd, 0.08));
        b.add_f32("diar.fc1.bias", &[hd as u64], &det_vals(905, hd, 0.02));
        b.add_bf16("diar.single_spk_head.weight", &[hd as u64, n_spk as u64], &det_vals(906, n_spk * hd, 0.2));
        b.add_f32("diar.single_spk_head.bias", &[n_spk as u64], &[0.3, -0.3, 0.2, -0.2, 0.4, -0.4, 0.1, -0.1]);
        b.add_f32("diar.sil_emb", &[d as u64], &det_vals(907, d, 0.1));

        b.finish()
    }

    #[test]
    fn logf_u10_matches_libm_and_edge_cases() {
        for &x in &[0.001f32, 0.25, 0.5, 0.75, 0.999, 1.0, 2.5, 10.0, 1e-38] {
            let got = logf_u10(x);
            let want = x.ln();
            assert!((got - want).abs() <= 2e-6 * (1.0 + want.abs()), "x={}: got {} want {}", x, got, want);
        }
        assert!(logf_u10(0.0).is_infinite() && logf_u10(0.0).is_sign_negative());
        assert!(logf_u10(f32::INFINITY).is_infinite() && logf_u10(f32::INFINITY).is_sign_positive());
        assert!(logf_u10(-1.0).is_nan());
        assert!(logf_u10(f32::NAN).is_nan());
    }

    #[test]
    fn aosc_compresses_8_speakers_with_learned_sil_emb() {
        let p = StreamParams {
            chunk_len: 8,
            left_context: 0,
            right_context: 2,
            fifo_len: 4,
            spkcache_len: 32, // 8 speakers * (3 speech + 1 sil)
            update_period: 8,
            sil_frames_per_spk: 1,
            pred_score_threshold: 0.25,
            scores_boost_latest: 0.05,
            sil_threshold: 0.2,
            strong_boost_rate: 0.75,
            weak_boost_rate: 1.5,
            min_pos_scores_rate: 0.5,
            max_index: 99999,
        };
        let d = 4;
        let ns = 8;
        let sil_emb = vec![99.0f32, -99.0, 42.0, -42.0];
        let mut st = StreamState::new(d, ns);
        // Feed 8 chunks, one active speaker per chunk (0..7) so all 8 speakers appear.
        for spk in 0..8 {
            let t_diar = 10; // 8 chunk + 2 right context
            let mut embs = vec![0.0f32; t_diar * d];
            for i in 0..t_diar {
                embs[i * d] = (spk * 100 + i) as f32;
                embs[i * d + 1] = spk as f32;
            }
            let s0 = st.spkcache_frames();
            let f0 = st.fifo_frames();
            let t_cat = s0 + f0 + t_diar;
            let mut preds80 = vec![0.01f32; t_cat * ns];
            if s0 > 0 {
                preds80[..s0 * ns].copy_from_slice(&st.spkcache_preds);
            }
            if f0 > 0 {
                preds80[s0 * ns..(s0 + f0) * ns].copy_from_slice(&st.fifo_preds);
            }
            for i in 0..t_diar {
                preds80[(s0 + f0 + i) * ns + spk] = 0.95;
            }
            st.update(&p, &embs, &preds80, 0, 2, &sil_emb);
            assert!(st.spkcache_frames() <= p.spkcache_len);
            assert!(st.fifo_frames() <= p.fifo_len);
        }
        assert!(st.compressed);
        assert!(st.compress_count > 0);
        assert_eq!(st.spkcache_frames(), p.spkcache_len);
        // Every speaker gets its silence pad filled with `sil_emb` and zero preds.
        let sil_slots = (0..st.spkcache_frames())
            .filter(|&i| &st.spkcache[i * d..(i + 1) * d] == sil_emb.as_slice() && st.spkcache_preds[i * ns..(i + 1) * ns].iter().all(|&v| v == 0.0))
            .count();
        assert!(sil_slots >= 8, "expected at least 8 silence slots, got {}", sil_slots);
    }

    #[test]
    fn synthetic_gguf_streaming_matches_offline_and_snapshot() {
        let bytes = synthetic_gguf(2, 32, 4, 64, 16);
        let g = gguf::parse(&bytes).expect("parse synthetic nemotron3_diar GGUF");
        let src = MemSource(bytes);
        let par: Arc<dyn Parallel> = Arc::new(Serial);
        let mut loader = CpuLoader::new(par.clone());
        let model = load(&g, &src, &mut loader).expect("load synthetic model");
        assert_eq!(model.n_spk, 8);
        assert_eq!(model.output_frame_ms(), 10);

        let mut fe = Frontend::new(MelConfig {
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
        fe.set_tables(Some(&model.mel_filters), Some(&model.mel_window)).expect("tables");

        let mut ops = CpuOps::new(loader.finish(), &PORTABLE, par.clone());
        let params = model.params(Preset::Default);
        let plan = model.plan(&mut ops, &params).expect("plan");

        // 2.677 s of non-hop-aligned synthetic audio (exercises multiple chunks,
        // AOSC compression, and partial final chunk clamping).
        let n_samples = 42_837usize;
        let pcm: Vec<f32> = (0..n_samples)
            .map(|i| {
                let t = i as f32 / 16000.0;
                0.4 * (2.0 * std::f32::consts::PI * (220.0 + 180.0 * (t * 2.0).sin()) * t).sin()
            })
            .collect();
        let expected_frames = n_samples / model.mel.hop;

        let cfg = Config { mode: Mode::FixedGrid, params, threshold: 0.5 };
        // Offline (single feed + flush).
        let mut s_off = Stream::new(&model, cfg, 0x1234);
        let u1 = s_off.feed(&model, &fe, &mut ops, &plan, par.as_ref(), &pcm).expect("offline feed");
        let u2 = s_off.flush(&model, &fe, &mut ops, &plan, par.as_ref()).expect("offline flush");
        let mut off_probs = u1.probs;
        off_probs.extend_from_slice(&u2.probs);
        assert_eq!(off_probs.len(), expected_frames * 8);
        assert!(off_probs.iter().all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)));
        assert_eq!(s_off.committed_ms(), (expected_frames * 10) as i64);
        assert!(s_off.state().compressed, "expected AOSC compression to trigger");

        // Streaming in odd 173 ms pieces (2768 samples) must equal offline bit-for-bit.
        let mut s_inc = Stream::new(&model, cfg, 0x1234);
        let mut inc_probs = Vec::new();
        for part in pcm.chunks(2768) {
            let u = s_inc.feed(&model, &fe, &mut ops, &plan, par.as_ref(), part).expect("inc feed");
            inc_probs.extend_from_slice(&u.probs);
        }
        let u = s_inc.flush(&model, &fe, &mut ops, &plan, par.as_ref()).expect("inc flush");
        inc_probs.extend_from_slice(&u.probs);
        assert_eq!(inc_probs, off_probs);

        // Snapshot mid-stream + restore must also match bit-for-bit.
        let half = 21_000usize;
        let mut s_a = Stream::new(&model, cfg, 0x1234);
        let mut snap_probs = Vec::new();
        for part in pcm[..half].chunks(3000) {
            snap_probs.extend_from_slice(&s_a.feed(&model, &fe, &mut ops, &plan, par.as_ref(), part).unwrap().probs);
        }
        let snap = s_a.snapshot();
        let mut s_b = Stream::new(&model, cfg, 0x1234);
        s_b.restore(&snap).expect("restore");
        assert_eq!(s_b.samples_fed() as usize, half);
        for part in pcm[half..].chunks(3000) {
            snap_probs.extend_from_slice(&s_b.feed(&model, &fe, &mut ops, &plan, par.as_ref(), part).unwrap().probs);
        }
        snap_probs.extend_from_slice(&s_b.flush(&model, &fe, &mut ops, &plan, par.as_ref()).unwrap().probs);
        assert_eq!(snap_probs, off_probs);

        // Sub-hop input (< 160 samples) produces empty OK output.
        let mut s_short = Stream::new(&model, cfg, 0x1234);
        let us1 = s_short.feed(&model, &fe, &mut ops, &plan, par.as_ref(), &pcm[..100]).unwrap();
        let us2 = s_short.flush(&model, &fe, &mut ops, &plan, par.as_ref()).unwrap();
        assert!(us1.probs.is_empty() && us1.turns.is_empty());
        assert!(us2.probs.is_empty() && us2.turns.is_empty());
        assert_eq!(s_short.committed_ms(), 0);

        ops.arena_free(plan.arena);
    }

    #[test]
    fn turn_postprocessing_handles_8_overlapping_speakers() {
        let bytes = synthetic_gguf(1, 32, 4, 64, 16);
        let g = gguf::parse(&bytes).unwrap();
        let src = MemSource(bytes);
        let par: Arc<dyn Parallel> = Arc::new(Serial);
        let mut loader = CpuLoader::new(par);
        let model = load(&g, &src, &mut loader).unwrap();
        let mut st = Stream::new(&model, Config { mode: Mode::FixedGrid, params: model.stream, threshold: 0.5 }, 1);
        // 20 frames (200 ms) where speakers 0..7 speak in staggered overlapping intervals.
        let mut probs = vec![0.1f32; 20 * 8];
        for spk in 0..8 {
            for f in (spk * 2)..(spk * 2 + 5).min(20) {
                probs[f * 8 + spk] = 0.8 + 0.01 * spk as f32;
            }
        }
        let mut up = Update::default();
        st.commit(&probs, &mut up);
        st.close_pieces(&mut up);
        // Speakers 0..6 closed before frame 20; speaker 7 (frames 14..19) also closed at 19.
        assert_eq!(up.turns.len(), 8);
        for spk in 0..8u32 {
            let t = up.turns.iter().find(|t| t.slot == spk).expect("turn for speaker");
            assert_eq!(t.t0_ms, (spk as i64) * 20);
            assert_eq!(t.t1_ms, ((spk as i64) * 2 + 5).min(20) * 10);
            assert!(!t.open);
            assert!(t.p > 0.79);
        }
    }
}
