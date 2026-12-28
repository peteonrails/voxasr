//! Streaming Sortformer diarizer (NVIDIA's `diar_streaming_sortformer_4spk`):
//! a FastConformer encoder (NEST), a projection to the Transformer width, a
//! post-LN Transformer encoder and a sigmoid head with one output per speaker
//! slot, run chunk by chunk over a speaker cache and a FIFO of earlier
//! frames.
//!
//! Sources: Park et al., "Sortformer" (2024) and Medennikov et al.,
//! "Streaming Sortformer" (2025) for the model and the arrival-order speaker
//! cache (AOSC); NeMo's `SortformerEncLabelModel` and `SortformerModules`
//! (Apache-2.0) for its exact behaviour. [`StreamState::update`] and the
//! cache compression are translations of NeMo's `streaming_update`,
//! `_compress_spkcache` and the helpers it calls (see PROVENANCE.md).
//!
//! Per chunk ([`Sortformer::pre_encode`], then [`Sortformer::forward`]):
//! 1. subsample the chunk's mel window (with one 80 ms frame of context on
//!    each side where there is audio) to 80 ms frames: NeMo's `pre_encode`;
//! 2. run the conformer layers over `[speaker cache | FIFO | chunk]`, scaled
//!    by sqrt(d_model) (`xscaling`), with full relative-position attention;
//! 3. project to the Transformer width, run the 18 post-LN Transformer
//!    blocks, then ReLU, a hidden layer, ReLU, the speaker head, sigmoid;
//! 4. move the chunk's frames through the FIFO into the speaker cache,
//!    compressing the cache to its size when it overflows ([`StreamState`]).

use crate::conformer::{rel_positions, Encoder, Norm, Plan, Positions};
use crate::gguf::{Gguf, TensorSource};
use crate::load::{self, host, key_usize, mat, norm, vecw};
use crate::mel::MelConfig;
use crate::ops::{Act, Buf, EngineError, Ops, Weight, WeightSink};

/// One post-LN Transformer block (NeMo `TransformerEncoderBlock`,
/// `pre_ln = false`): x = LN1(x + MHA(x)); x = LN2(x + FF(x)).
pub struct TfLayer {
    /// q, k, v stacked: [3d][d], and their biases [3d].
    pub qkv: Weight,
    pub qkv_b: Weight,
    pub out: Weight,
    pub out_b: Weight,
    pub norm1: Norm,
    pub ff_in: Weight,
    pub ff_in_b: Weight,
    pub ff_out: Weight,
    pub ff_out_b: Weight,
    pub norm2: Norm,
}

/// Chunk geometry and cache settings, in 80 ms frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamParams {
    pub chunk_len: usize,
    pub left_context: usize,
    pub right_context: usize,
    pub fifo_len: usize,
    pub spkcache_len: usize,
    pub update_period: usize,
    /// Mean-silence frames kept at the end of each speaker's cache block.
    pub sil_frames_per_spk: usize,
    pub pred_score_threshold: f32,
    pub scores_boost_latest: f32,
    pub sil_threshold: f32,
    pub strong_boost_rate: f32,
    pub weak_boost_rate: f32,
    pub min_pos_scores_rate: f32,
}

/// Operating points: the GGUF's (the model card's training setting) and the
/// model card's published latency presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    /// The GGUF's `stream.*` keys.
    Default,
    /// 30.4 s latency: chunk 340, right context 40, FIFO 40, update 300.
    VeryHigh,
    /// 1.04 s latency (Sortformer: chunk 6, rc 7, FIFO 188, update 144;
    /// Nemotron-3-Diarization: chunk 9, rc 4, FIFO 264, update 222).
    Low,
    /// 0.64 s latency (Nemotron-3-Diarization: chunk 6, rc 2, FIFO 264, update 222;
    /// Sortformer maps to Low).
    VeryLow,
    /// 0.32 s latency (Nemotron-3-Diarization: chunk 3, rc 1, FIFO 264, update 222;
    /// Sortformer maps to Low).
    UltraLow,
}

pub struct Sortformer {
    pub encoder: Encoder,
    pub xscale: f32,
    pub proj_w: Weight,
    pub proj_b: Weight,
    pub tf: Vec<TfLayer>,
    pub tf_d: usize,
    pub tf_heads: usize,
    pub tf_ff: usize,
    pub fc1_w: Weight,
    pub fc1_b: Weight,
    pub head_w: Weight,
    pub head_b: Weight,
    pub n_spk: usize,
    /// Mel frames per output frame (8).
    pub subsampling: usize,
    pub mel: MelConfig,
    /// The GGUF's stream settings.
    pub stream: StreamParams,
}

/// Activation buffers for one diarizer session.
pub struct SfPlan {
    pub enc: Plan,
    /// Longest [cache | FIFO | chunk] sequence the buffers take.
    pub cap_t: usize,
    pub tf_x: Buf,
    pub tf_y: Buf,
    pub tf_qkv: Buf,
    pub tf_att: Buf,
    pub tf_big: Buf,
    pub preds: Buf,
    /// Each conformer layer's projected relative positions for `cap_t`
    /// frames: they depend only on the length, so they are computed once.
    pub pos_proj: Vec<Buf>,
}

impl Sortformer {
    /// Settings for `preset`. The AOSC constants are the model's training
    /// configuration (its NeMo `sortformer_modules`), which the GGUF does not
    /// carry: 3 silence frames per speaker, prediction floor 0.25, latest
    /// boost 0.05, silence threshold 0.2, boost rates 0.75 and 1.5, minimum
    /// positive-score rate 0.5.
    pub fn params(&self, preset: Preset) -> StreamParams {
        let mut p = self.stream;
        match preset {
            Preset::Default => {}
            Preset::VeryHigh => {
                p.chunk_len = 340;
                p.right_context = 40;
                p.fifo_len = 40;
                p.update_period = 300;
                p.spkcache_len = 188;
            }
            Preset::Low | Preset::VeryLow | Preset::UltraLow => {
                p.chunk_len = 6;
                p.right_context = 7;
                p.fifo_len = 188;
                p.update_period = 144;
                p.spkcache_len = 188;
            }
        }
        p
    }

    /// Longest sequence the layers see under `p`.
    pub fn max_t(&self, p: &StreamParams) -> usize {
        p.spkcache_len + p.fifo_len + p.left_context + p.chunk_len + p.right_context
    }

    /// Buffers for chunks under `p`.
    pub fn plan(&self, ops: &mut dyn Ops, p: &StreamParams) -> Result<(SfPlan, Vec<f32>), EngineError> {
        let cap_mel = (p.left_context + p.chunk_len + p.right_context) * self.subsampling;
        let cap_t = self.max_t(p);
        let enc = self.encoder.plan_with(ops, cap_mel, cap_t)?;
        let a = enc.arena;
        let tfd = self.tf_d;
        let r = (|| -> Result<[Buf; 6], EngineError> {
            Ok([
                ops.buffer(a, cap_t * tfd)?,
                ops.buffer(a, cap_t * tfd)?,
                ops.buffer(a, cap_t * 3 * tfd)?,
                ops.buffer(a, cap_t * tfd)?,
                ops.buffer(a, cap_t * self.tf_ff)?,
                ops.buffer(a, cap_t * self.n_spk)?,
            ])
        })();
        let plan = match r {
            Ok(b) => SfPlan { enc, cap_t, tf_x: b[0], tf_y: b[1], tf_qkv: b[2], tf_att: b[3], tf_big: b[4], preds: b[5], pos_proj: Vec::new() },
            Err(e) => {
                ops.arena_free(a);
                return Err(e);
            }
        };
        // Relative positions for cap_t stay resident; a shorter sequence
        // reads the middle rows.
        let d = self.encoder.d_model;
        let mut pos = vec![0.0f32; (2 * cap_t - 1) * d];
        rel_positions(cap_t, d, &mut pos);
        let mut plan = plan;
        let r = (|| -> Result<(), EngineError> {
            ops.write(plan.enc.pos_in, &pos)?;
            for _ in 0..self.encoder.layers.len() {
                plan.pos_proj.push(ops.buffer(a, (2 * cap_t - 1) * d)?);
            }
            self.encoder.project_positions(ops, plan.enc.pos_in, cap_t, &plan.pos_proj);
            ops.flush()
        })();
        if let Err(e) = r {
            ops.arena_free(a);
            return Err(e);
        }
        Ok((plan, pos))
    }

    /// Subsample `n_mel` mel frames (`[n_mel][n_mels]`): NeMo's `pre_encode`.
    /// Returns the frames, `[T][d_model]`, unscaled.
    pub fn pre_encode(&self, ops: &mut dyn Ops, plan: &SfPlan, mel: &[f32], n_mel: usize) -> Result<Vec<f32>, EngineError> {
        let d = self.encoder.d_model;
        ops.upload(plan.enc.mel, &mel[..n_mel * self.encoder.n_mels])?;
        let t = self.encoder.subsample(ops, &plan.enc, n_mel);
        ops.flush()?;
        let mut out = vec![0.0f32; t * d];
        ops.read(plan.enc.x, &mut out)?;
        Ok(out)
    }

    /// Speaker probabilities `[t][n_spk]` for `t` pre-encoded frames
    /// (`[t][d_model]`, already scaled by `xscale`).
    pub fn forward(&self, ops: &mut dyn Ops, plan: &SfPlan, emb: &[f32], t: usize, preds: &mut [f32]) -> Result<(), EngineError> {
        let d = self.encoder.d_model;
        let tfd = self.tf_d;
        if t == 0 || t > plan.cap_t {
            return Err(EngineError::Failed(format!("sortformer: {} frames (at most {})", t, plan.cap_t)));
        }
        ops.upload(plan.enc.x, &emb[..t * d])?;
        let enc = self.encoder.layers_with(ops, &plan.enc, Positions::Projected(&plan.pos_proj, plan.cap_t), t);
        ops.matmul(enc, &self.proj_w, Some(&self.proj_b), plan.tf_x, t, Act::None, 0.0);
        let eps = 1e-5;
        let dk = tfd / self.tf_heads;
        for l in &self.tf {
            ops.matmul(plan.tf_x, &l.qkv, Some(&l.qkv_b), plan.tf_qkv, t, Act::None, 0.0);
            ops.attention(plan.tf_qkv, plan.tf_att, t, self.tf_heads, dk, None);
            ops.matmul(plan.tf_att, &l.out, Some(&l.out_b), plan.tf_x, t, Act::None, 1.0);
            ops.layer_norm(plan.tf_x, plan.tf_y, t, tfd, &l.norm1.gamma, &l.norm1.beta, eps);
            ops.matmul(plan.tf_y, &l.ff_in, Some(&l.ff_in_b), plan.tf_big, t, Act::Relu, 0.0);
            ops.matmul(plan.tf_big, &l.ff_out, Some(&l.ff_out_b), plan.tf_y, t, Act::None, 1.0);
            ops.layer_norm(plan.tf_y, plan.tf_x, t, tfd, &l.norm2.gamma, &l.norm2.beta, eps);
        }
        // Head: ReLU, hidden layer, ReLU, speaker layer, sigmoid.
        ops.activate(plan.tf_x, plan.tf_y, t * tfd, Act::Relu);
        ops.matmul(plan.tf_y, &self.fc1_w, Some(&self.fc1_b), plan.tf_x, t, Act::Relu, 0.0);
        ops.matmul(plan.tf_x, &self.head_w, Some(&self.head_b), plan.preds, t, Act::Sigmoid, 0.0);
        ops.flush()?;
        ops.read(plan.preds, &mut preds[..t * self.n_spk])
    }
}

/// Load the model's weights into `ops`.
pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Sortformer, String> {
    if g.get_str("general.architecture")? != "sortformer" {
        return Err(String::from("not a sortformer model"));
    }
    let k = |name: &str| key_usize(g, &format!("stt.sortformer.{}", name));
    let n_layers = k("encoder.n_layers")?;
    let d = k("encoder.d_model")?;
    let heads = k("encoder.n_heads")?;
    let d_ff = k("encoder.d_ff")?;
    let kconv = k("encoder.conv_kernel")?;
    let sub = k("encoder.subsampling_factor")?;
    let c = k("encoder.subsampling_channels")?;
    let n_mels = key_usize(g, "stt.frontend.num_mels")?;
    if sub != 8 {
        return Err(String::from("only 8x subsampling is supported"));
    }
    if k("encoder.feat_in")? != n_mels {
        return Err(String::from("encoder input width does not match the mel frontend"));
    }
    if g.get_str("stt.sortformer.encoder.conv_norm_type")? != "batch_norm" {
        return Err(String::from("only batch_norm conv norm is supported"));
    }
    let tf_layers = k("transformer.n_layers")?;
    let tfd = k("transformer.d_model")?;
    let tf_heads = k("transformer.n_heads")?;
    let tf_ff = k("transformer.d_ff")?;
    if g.get_str("stt.sortformer.transformer.activation")? != "relu" || g.get_bool("stt.sortformer.transformer.pre_ln")? {
        return Err(String::from("only a post-LN ReLU transformer is supported"));
    }
    if tf_heads == 0 || tfd % tf_heads != 0 {
        return Err(String::from("bad transformer hyperparameters"));
    }
    let n_spk = k("max_speakers")?;
    if n_spk == 0 || n_spk > 16 {
        return Err(String::from("bad speaker count"));
    }
    let hop = key_usize(g, "stt.frontend.hop_length")?;
    if k("frame_hop")? != hop * sub {
        return Err(String::from("frame hop does not match the frontend"));
    }
    let sr = key_usize(g, "stt.frontend.sample_rate")?;
    let normalize = match g.get_str("stt.frontend.normalize")? {
        "none" => false,
        "per_feature" => true,
        other => return Err(format!("unsupported mel normalization '{}'", other)),
    };
    if g.get_str("stt.frontend.window")? != "hann" {
        return Err(String::from("unsupported frontend window"));
    }
    let mel = MelConfig {
        sample_rate: sr,
        n_fft: key_usize(g, "stt.frontend.n_fft")?,
        win_length: key_usize(g, "stt.frontend.win_length")?,
        hop,
        n_mels,
        // NeMo's defaults (lowfreq 0, highfreq sr/2) when the file has none.
        f_min: g.get_f64("stt.frontend.f_min").unwrap_or(0.0),
        f_max: g.get_f64("stt.frontend.f_max").unwrap_or(sr as f64 / 2.0),
        preemph: g.get_f64("stt.frontend.pre_emphasis")? as f32,
        normalize,
    };
    // NEST encoder: biases everywhere, full-context attention (no local
    // window: the model was trained with att_context_size [-1, -1]).
    let encoder = load::encoder(g, src, ops, &load::EncoderShape { n_layers, d, heads, d_ff, kconv, channels: c, n_mels, att_window: 0, use_bias: true })?;
    let d64 = d as u64;
    let t64 = tfd as u64;
    let mut tf = Vec::with_capacity(tf_layers);
    for li in 0..tf_layers {
        let p = format!("tf.blocks.{}", li);
        let qi = g.expect(&format!("{}.attn.q.weight", p), &[t64, t64])?;
        let ki = g.expect(&format!("{}.attn.k.weight", p), &[t64, t64])?;
        let vi = g.expect(&format!("{}.attn.v.weight", p), &[t64, t64])?;
        let qkv = load::mat_from(g, src, ops, &format!("{}.attn.qkv", p), &[qi, ki, vi], 3 * tfd, tfd)?;
        let mut qkv_b = host(g, src, &format!("{}.attn.q.bias", p), &[t64])?;
        qkv_b.extend_from_slice(&host(g, src, &format!("{}.attn.k.bias", p), &[t64])?);
        qkv_b.extend_from_slice(&host(g, src, &format!("{}.attn.v.bias", p), &[t64])?);
        tf.push(TfLayer {
            qkv,
            qkv_b: ops.weight_f32(&qkv_b, 1, 3 * tfd).map_err(|e| format!("{}.attn.qkv bias: {}", p, e))?,
            out: mat(g, src, ops, &format!("{}.attn.out.weight", p), &[t64, t64], tfd, tfd)?,
            out_b: vecw(g, src, ops, &format!("{}.attn.out.bias", p), tfd)?,
            norm1: norm(g, src, ops, &format!("{}.norm_1", p), tfd)?,
            ff_in: mat(g, src, ops, &format!("{}.ff.in.weight", p), &[t64, tf_ff as u64], tf_ff, tfd)?,
            ff_in_b: vecw(g, src, ops, &format!("{}.ff.in.bias", p), tf_ff)?,
            ff_out: mat(g, src, ops, &format!("{}.ff.out.weight", p), &[tf_ff as u64, t64], tfd, tf_ff)?,
            ff_out_b: vecw(g, src, ops, &format!("{}.ff.out.bias", p), tfd)?,
            norm2: norm(g, src, ops, &format!("{}.norm_2", p), tfd)?,
        });
    }
    let stream = StreamParams {
        chunk_len: k("stream.chunk_len")?,
        left_context: 1,
        right_context: 1,
        fifo_len: k("stream.fifo_len")?,
        spkcache_len: k("stream.spkcache_len")?,
        update_period: k("stream.spkcache_update_period")?,
        sil_frames_per_spk: 3,
        pred_score_threshold: 0.25,
        scores_boost_latest: 0.05,
        sil_threshold: 0.2,
        strong_boost_rate: 0.75,
        weak_boost_rate: 1.5,
        min_pos_scores_rate: 0.5,
    };
    if stream.chunk_len == 0 || stream.spkcache_len < (1 + stream.sil_frames_per_spk) * n_spk {
        return Err(String::from("bad stream settings"));
    }
    Ok(Sortformer {
        encoder,
        xscale: (d as f32).sqrt(),
        proj_w: mat(g, src, ops, "diar.encoder_proj.weight", &[d64, t64], tfd, d)?,
        proj_b: vecw(g, src, ops, "diar.encoder_proj.bias", tfd)?,
        tf,
        tf_d: tfd,
        tf_heads,
        tf_ff,
        fc1_w: mat(g, src, ops, "diar.fc1.weight", &[t64, t64], tfd, tfd)?,
        fc1_b: vecw(g, src, ops, "diar.fc1.bias", tfd)?,
        head_w: mat(g, src, ops, "diar.single_spk_head.weight", &[t64, n_spk as u64], n_spk, tfd)?,
        head_b: vecw(g, src, ops, "diar.single_spk_head.bias", n_spk)?,
        n_spk,
        subsampling: sub,
        mel,
        stream,
    })
}

/// The speaker cache, FIFO and silence profile carried between chunks
/// (NeMo's `StreamingSortformerState`, synchronous form, batch of one).
/// Embeddings are pre-encode outputs, `d` floats per frame.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamState {
    pub d: usize,
    pub n_spk: usize,
    pub spkcache: Vec<f32>,
    pub spkcache_preds: Vec<f32>,
    pub fifo: Vec<f32>,
    pub fifo_preds: Vec<f32>,
    pub mean_sil_emb: Vec<f32>,
    pub n_sil_frames: u64,
    pub compressed: bool,
}

impl StreamState {
    pub fn new(d: usize, n_spk: usize) -> StreamState {
        StreamState { d, n_spk, spkcache: Vec::new(), spkcache_preds: Vec::new(), fifo: Vec::new(), fifo_preds: Vec::new(), mean_sil_emb: vec![0.0; d], n_sil_frames: 0, compressed: false }
    }

    pub fn spkcache_frames(&self) -> usize {
        self.spkcache.len() / self.d
    }

    pub fn fifo_frames(&self) -> usize {
        self.fifo.len() / self.d
    }

    /// `[spkcache | fifo | chunk]` scaled by `xscale`, the layers' input.
    pub fn assemble(&self, chunk: &[f32], xscale: f32, out: &mut Vec<f32>) {
        out.clear();
        for part in [&self.spkcache[..], &self.fifo[..], chunk] {
            for &v in part {
                out.push(v * xscale);
            }
        }
    }

    /// Move a chunk through the FIFO into the speaker cache: NeMo's
    /// `streaming_update`. `chunk` is the chunk's pre-encoded frames with
    /// `lc` and `rc` context frames, `preds` the probabilities of the whole
    /// `[spkcache | fifo | chunk]` sequence. Returns the probabilities of the
    /// chunk's own frames.
    pub fn update(&mut self, p: &StreamParams, chunk: &[f32], preds: &[f32], lc: usize, rc: usize) -> Vec<f32> {
        let d = self.d;
        let ns = self.n_spk;
        let sc = self.spkcache_frames();
        let ff = self.fifo_frames();
        let chunk_len = chunk.len() / d - lc - rc;
        // fifo_preds are refreshed from this step's predictions.
        self.fifo_preds = preds[sc * ns..(sc + ff) * ns].to_vec();
        let c0 = sc + ff + lc;
        let chunk_preds = preds[c0 * ns..(c0 + chunk_len) * ns].to_vec();
        self.fifo.extend_from_slice(&chunk[lc * d..(lc + chunk_len) * d]);
        self.fifo_preds.extend_from_slice(&chunk_preds);
        if ff + chunk_len > p.fifo_len {
            let mut pop = p.update_period;
            if chunk_len + ff > p.fifo_len && chunk_len + ff - p.fifo_len > pop {
                pop = chunk_len + ff - p.fifo_len;
            }
            if pop > ff + chunk_len {
                pop = ff + chunk_len;
            }
            let pop_embs: Vec<f32> = self.fifo[..pop * d].to_vec();
            let pop_preds: Vec<f32> = self.fifo_preds[..pop * ns].to_vec();
            self.silence_profile(p, &pop_embs, &pop_preds);
            self.fifo.drain(..pop * d);
            self.fifo_preds.drain(..pop * ns);
            self.spkcache.extend_from_slice(&pop_embs);
            if self.compressed {
                self.spkcache_preds.extend_from_slice(&pop_preds);
            } else {
                // Before the first compression, the cache's frames take this
                // step's fresh predictions.
                let mut fresh = preds[..sc * ns].to_vec();
                fresh.extend_from_slice(&pop_preds);
                self.spkcache_preds = fresh;
            }
            if self.spkcache_frames() > p.spkcache_len {
                self.compress(p);
                self.compressed = true;
            }
        }
        chunk_preds
    }

    /// NeMo's `_get_silence_profile`: frames whose probabilities sum below
    /// `sil_threshold` update the running mean silence embedding.
    fn silence_profile(&mut self, p: &StreamParams, embs: &[f32], preds: &[f32]) {
        let d = self.d;
        let ns = self.n_spk;
        let n = preds.len() / ns;
        let mut sum = vec![0.0f32; d];
        let mut count = 0u64;
        for f in 0..n {
            let mut s = 0.0f32;
            for k in 0..ns {
                s += preds[f * ns + k];
            }
            if s < p.sil_threshold {
                count += 1;
                for e in 0..d {
                    sum[e] += embs[f * d + e];
                }
            }
        }
        if count == 0 {
            return;
        }
        let total = self.n_sil_frames + count;
        for e in 0..d {
            self.mean_sil_emb[e] = (self.mean_sil_emb[e] * (self.n_sil_frames as f32) + sum[e]) / (total as f32);
        }
        self.n_sil_frames = total;
    }

    /// NeMo's `_compress_spkcache`: keep the `spkcache_len` most useful
    /// frames, per speaker in arrival order, each speaker's block ending in
    /// `sil_frames_per_spk` copies of the mean silence embedding.
    fn compress(&mut self, p: &StreamParams) {
        let d = self.d;
        let ns = self.n_spk;
        let n = self.spkcache_frames();
        let preds = &self.spkcache_preds;
        let per_spk = p.spkcache_len / ns - p.sil_frames_per_spk;
        let strong = (per_spk as f32 * p.strong_boost_rate).floor() as usize;
        let weak = (per_spk as f32 * p.weak_boost_rate).floor() as usize;
        let min_pos = (per_spk as f32 * p.min_pos_scores_rate).floor() as usize;
        // Log-probability scores, high for confident single-speaker frames.
        let thr = p.pred_score_threshold;
        let mut scores = vec![0.0f32; n * ns];
        for f in 0..n {
            let row = &preds[f * ns..(f + 1) * ns];
            let mut sum1 = 0.0f32;
            for k in 0..ns {
                sum1 += (1.0 - row[k]).max(thr).ln();
            }
            for k in 0..ns {
                let lp = row[k].max(thr).ln();
                let l1 = (1.0 - row[k]).max(thr).ln();
                scores[f * ns + k] = lp - l1 + sum1 - 0.5f32.ln();
            }
        }
        // Non-speech is disabled; so is non-positive (overlapped) speech for
        // speakers with at least `min_pos` positive frames.
        for f in 0..n {
            for k in 0..ns {
                if preds[f * ns + k] <= 0.5 {
                    scores[f * ns + k] = f32::NEG_INFINITY;
                }
            }
        }
        for k in 0..ns {
            let mut pos = 0;
            for f in 0..n {
                if scores[f * ns + k] > 0.0 {
                    pos += 1;
                }
            }
            if pos >= min_pos {
                for f in 0..n {
                    let s = scores[f * ns + k];
                    if preds[f * ns + k] > 0.5 && (s <= 0.0 || s.is_nan()) {
                        scores[f * ns + k] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        if p.scores_boost_latest > 0.0 {
            for f in p.spkcache_len..n {
                for k in 0..ns {
                    scores[f * ns + k] += p.scores_boost_latest;
                }
            }
        }
        // Strong boost: every speaker keeps at least `strong` frames; weak
        // boost: no speaker crowds out the others.
        boost_topk(&mut scores, n, ns, strong, -2.0 * 0.5f32.ln());
        boost_topk(&mut scores, n, ns, weak, -0.5f32.ln());
        // Each speaker's block gets `sil_frames_per_spk` slots past its
        // frames, scored +inf so they are always kept.
        let nf = n + p.sil_frames_per_spk;
        let mut flat: Vec<(f32, usize)> = Vec::with_capacity(nf * ns);
        for k in 0..ns {
            for f in 0..nf {
                let s = if f < n { scores[f * ns + k] } else { f32::INFINITY };
                flat.push((s, k * nf + f));
            }
        }
        let keep = top_indices(&mut flat, p.spkcache_len);
        // Kept frames in index order (speaker-major, then time); -inf picks
        // (fewer usable frames than slots) and the silence slots take the
        // mean silence embedding and zero probabilities.
        let mut idx: Vec<(usize, bool)> = keep.iter().map(|&(s, i)| if s == f32::NEG_INFINITY { (usize::MAX, true) } else { (i, false) }).collect();
        idx.sort_by_key(|x| x.0);
        let mut embs = Vec::with_capacity(p.spkcache_len * d);
        let mut new_preds = Vec::with_capacity(p.spkcache_len * ns);
        for (i, dis) in idx {
            let f = if dis { usize::MAX } else { i % nf };
            if dis || f >= n {
                embs.extend_from_slice(&self.mean_sil_emb);
                new_preds.extend(std::iter::repeat_n(0.0f32, ns));
            } else {
                embs.extend_from_slice(&self.spkcache[f * d..(f + 1) * d]);
                new_preds.extend_from_slice(&self.spkcache_preds[f * ns..(f + 1) * ns]);
            }
        }
        self.spkcache = embs;
        self.spkcache_preds = new_preds;
    }
}

/// The `k` largest `(score, index)` pairs: higher score first, ties to the
/// lower index.
fn top_indices(v: &mut [(f32, usize)], k: usize) -> Vec<(f32, usize)> {
    v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
    v[..k.min(v.len())].to_vec()
}

/// NeMo's `_boost_topk_scores`: add `by` to each speaker's `k` best frames
/// (a frame at -inf stays there).
fn boost_topk(scores: &mut [f32], n: usize, ns: usize, k: usize, by: f32) {
    let mut col: Vec<(f32, usize)> = Vec::with_capacity(n);
    for s in 0..ns {
        col.clear();
        for f in 0..n {
            col.push((scores[f * ns + s], f));
        }
        for (_, f) in top_indices(&mut col, k) {
            scores[f * ns + s] += by;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> StreamParams {
        StreamParams {
            chunk_len: 8,
            left_context: 1,
            right_context: 1,
            fifo_len: 0,
            spkcache_len: 20,
            update_period: 8,
            sil_frames_per_spk: 1,
            pred_score_threshold: 0.25,
            scores_boost_latest: 0.05,
            sil_threshold: 0.2,
            strong_boost_rate: 0.75,
            weak_boost_rate: 1.5,
            min_pos_scores_rate: 0.5,
        }
    }

    /// One frame's embedding (d = 2) tags the frame; probabilities put the
    /// frame on speaker `spk` (or silence when None).
    fn chunk(start: usize, spk: &[Option<usize>], lc: usize, rc: usize) -> (Vec<f32>, Vec<f32>) {
        let mut e = Vec::new();
        let mut p = Vec::new();
        for i in 0..lc + spk.len() + rc {
            e.push((start + i) as f32);
            e.push(1.0);
            let s = if i >= lc && i < lc + spk.len() { spk[i - lc] } else { None };
            for k in 0..4 {
                p.push(if Some(k) == s { 0.9 } else { 0.01 });
            }
        }
        (e, p)
    }

    #[test]
    fn cache_fills_then_compresses_with_silence_slots() {
        let p = params();
        let mut st = StreamState::new(2, 4);
        let mut t = 0;
        for c in 0..6 {
            // Speaker 0 for the first chunks, then speaker 1, silence frames between.
            let spk: Vec<Option<usize>> = (0..8).map(|i| if i % 4 == 3 { None } else if c < 3 { Some(0) } else { Some(1) }).collect();
            let (e, cp) = chunk(t, &spk, 1, 1);
            // The model sees [cache | fifo | chunk]: cache frames keep their stored predictions.
            let mut preds = st.spkcache_preds.clone();
            preds.truncate(st.spkcache_frames() * 4);
            preds.resize(st.spkcache_frames() * 4, 0.0);
            preds.extend_from_slice(&cp);
            let out = st.update(&p, &e, &preds, 1, 1);
            assert_eq!(out.len(), 8 * 4);
            assert!(st.spkcache_frames() <= p.spkcache_len);
            assert_eq!(st.fifo_frames(), 0);
            t += 8;
        }
        assert!(st.compressed);
        assert_eq!(st.spkcache_frames(), p.spkcache_len);
        // Every speaker block ends in its silence slot: zero probabilities and
        // the mean silence embedding (silent frames are tagged, second value 1).
        let silent = (0..st.spkcache_frames()).filter(|&f| st.spkcache_preds[f * 4..f * 4 + 4].iter().all(|&v| v == 0.0)).count();
        assert!(silent >= 4, "silence slots: {}", silent);
        assert!(st.n_sil_frames > 0);
        assert_eq!(st.mean_sil_emb[1], 1.0);
        // Both speakers keep frames, speaker 0's (earlier) before speaker 1's.
        let first1 = (0..20).find(|&f| st.spkcache_preds[f * 4 + 1] > 0.5).unwrap();
        let last0 = (0..20).rev().find(|&f| st.spkcache_preds[f * 4] > 0.5).unwrap();
        assert!(last0 < first1);
    }

    #[test]
    fn top_indices_break_ties_to_the_lower_index() {
        let mut v = vec![(1.0, 3), (2.0, 5), (1.0, 1), (f32::NEG_INFINITY, 0), (1.0, 2)];
        let k = top_indices(&mut v, 3);
        assert_eq!(k.iter().map(|x| x.1).collect::<Vec<_>>(), vec![5, 1, 2]);
    }
}
