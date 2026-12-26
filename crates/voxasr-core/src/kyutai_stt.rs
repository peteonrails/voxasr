//! Kyutai STT (`general.architecture = "kyutai_stt"`):
//! 24 kHz Mimi neural audio codec encoder (SEANet causal conv encoder + 8-layer
//! Transformer with interleaved RoPE and LayerScale + replicate-padded 2x
//! downsample + 32-codebook SplitRVQ at 12.5 Hz) feeding a delayed-streams
//! Moshi/Helium Transformer LM (16 layers, d=2048, RMSNorm, SwiGLU, interleaved
//! RoPE, sliding-window KV cache) that predicts a SentencePiece text stream.
//!
//! Written against [`Ops`] and [`WeightSink`] so it runs on both CPU SIMD and
//! Vulkan GPU.

use crate::cohere::HostRows;
use crate::gguf::{Gguf, TensorSource};
use crate::load::{host, key_usize, mat, vecw};
use crate::ops::{Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};
use crate::parakeet::Word;

/// Number of 12.5 Hz frames processed per SEANet chunk (`10 * 1920 = 19200`
/// samples at 24 kHz, divisible by SEANet's total stride `4*5*6*8 = 960`).
const SEANET_CHUNK_FRAMES: usize = 10;
const SEANET_CHUNK_SAMPLES: usize = SEANET_CHUNK_FRAMES * 1920;

pub struct SeaneStage {
    pub stride: usize,
    pub in_c: usize,
    pub mid_c: usize,
    pub out_c: usize,
    pub res1_w: Weight,
    pub res1_b: Weight,
    pub res2_w: Weight,
    pub res2_b: Weight,
    pub down_w: Weight,
    pub down_b: Weight,
}

pub struct MimiEncLayer {
    pub norm1_w: Weight,
    pub norm1_b: Weight,
    pub attn_qkv: Weight,
    pub attn_out: Weight,
    pub norm2_w: Weight,
    pub norm2_b: Weight,
    pub ffn_up: Weight,
    pub ffn_down: Weight,
}

pub struct MimiEncoder {
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub dk: usize,
    pub d_ff: usize,
    pub context: usize,
    pub rope_theta: f64,
    pub n_q: usize,
    pub rvq_dim: usize,
    pub codebook_size: usize,
    pub conv0_w: Vec<f32>,
    pub conv0_b: Vec<f32>,
    pub stages: Vec<SeaneStage>,
    pub conv_last_w: Weight,
    pub conv_last_b: Weight,
    pub enc_layers: Vec<MimiEncLayer>,
    pub downsample_w: Weight,
    pub rvq_first_proj: Weight,
    pub rvq_rest_proj: Weight,
    pub rvq_cb: Vec<Weight>,
    pub rvq_bias: Vec<Weight>,
    /// Acoustic codebooks (`1..n_q`) kept on host for RVQ residual subtraction.
    pub rvq_rest_host: Vec<HostRows>,
}

pub struct LmLayer {
    pub norm1: Weight,
    pub attn_qkv: Weight,
    pub attn_out: Weight,
    pub norm2: Weight,
    pub ffn_in: Weight,
    pub ffn_out: Weight,
}

pub struct KyutaiStt {
    pub sample_rate: usize,
    pub frame_size: usize,
    pub frame_rate: f32,
    pub audio_delay_s: f32,
    pub silence_prefix_s: f32,
    pub mimi: MimiEncoder,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub dk: usize,
    pub d_ff: usize,
    pub context: usize,
    pub rope_theta: f64,
    pub rms_eps: f32,
    pub text_card: usize,
    pub audio_card: usize,
    pub text_padding_id: usize,
    pub end_of_padding_id: usize,
    pub text_emb: HostRows,
    pub audio_embs: Vec<HostRows>,
    pub layers: Vec<LmLayer>,
    pub out_norm: Weight,
    pub text_linear: Weight,
    pub vocab: Vec<String>,
}

pub struct Output {
    pub text: String,
    pub tokens: Vec<usize>,
    pub words: Vec<Word>,
}

fn key_f32(g: &Gguf, k: &str, default: f32) -> f32 {
    g.get_f64(k).map(|v| v as f32).unwrap_or(default)
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<KyutaiStt, String> {
    let sample_rate = key_usize(g, "kyutai_stt.sample_rate")?;
    let frame_size = key_usize(g, "kyutai_stt.frame_size")?;
    let frame_rate = key_f32(g, "kyutai_stt.frame_rate", 12.5);
    let audio_delay_s = key_f32(g, "kyutai_stt.audio_delay_seconds", 0.5);
    let silence_prefix_s = key_f32(g, "kyutai_stt.audio_silence_prefix_seconds", 0.0);

    let mimi_dim = key_usize(g, "kyutai_stt.mimi.dim")?;
    let mimi_layers = key_usize(g, "kyutai_stt.mimi.n_layers")?;
    let mimi_heads = key_usize(g, "kyutai_stt.mimi.n_heads")?;
    let mimi_d_ff = key_usize(g, "kyutai_stt.mimi.d_ff")?;
    let mimi_context = key_usize(g, "kyutai_stt.mimi.context")?;
    let mimi_rope_theta = key_f32(g, "kyutai_stt.mimi.rope_theta", 10000.0) as f64;
    let n_q = key_usize(g, "kyutai_stt.mimi.n_q")?;
    let rvq_dim = key_usize(g, "kyutai_stt.mimi.rvq_dim")?;
    let codebook_size = key_usize(g, "kyutai_stt.mimi.codebook_size")?;
    if mimi_heads == 0 || mimi_dim % mimi_heads != 0 {
        return Err(String::from("kyutai_stt: bad mimi head count"));
    }
    let mimi_dk = mimi_dim / mimi_heads;

    let dim = key_usize(g, "kyutai_stt.lm.dim")?;
    let n_layers = key_usize(g, "kyutai_stt.lm.n_layers")?;
    let n_heads = key_usize(g, "kyutai_stt.lm.n_heads")?;
    let d_ff = key_usize(g, "kyutai_stt.lm.d_ff")?;
    let context = key_usize(g, "kyutai_stt.lm.context")?;
    let rope_theta = key_f32(g, "kyutai_stt.lm.rope_theta", 100000.0) as f64;
    let rms_eps = key_f32(g, "kyutai_stt.lm.rms_eps", 1e-8);
    let text_card = key_usize(g, "kyutai_stt.lm.text_card")?;
    let audio_card = key_usize(g, "kyutai_stt.lm.audio_card")?;
    let text_padding_id = key_usize(g, "kyutai_stt.lm.text_padding_id")?;
    let end_of_padding_id = key_usize(g, "kyutai_stt.lm.end_of_padding_id")?;
    if n_heads == 0 || dim % n_heads != 0 {
        return Err(String::from("kyutai_stt: bad lm head count"));
    }
    let dk = dim / n_heads;

    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    if vocab.len() != text_card {
        return Err(format!("kyutai_stt: vocab len {} != text_card {}", vocab.len(), text_card));
    }

    // Mimi SEANet encoder weights (conv0 has k=7 which is not a multiple of 8
    // for Vulkan matmul, so it runs directly on the host).
    let conv0_w = host(g, src, "mimi.seanet.conv0.weight", &[7, 64])?;
    let conv0_b = host(g, src, "mimi.seanet.conv0.bias", &[64])?;

    let stage_specs = [(4usize, 64usize, 128usize), (5, 128, 256), (6, 256, 512), (8, 512, 1024)];
    let mut stages = Vec::with_capacity(stage_specs.len());
    for (s, &(stride, in_c, out_c)) in stage_specs.iter().enumerate() {
        let mid_c = in_c / 2;
        let down_k = 2 * stride;
        let p = format!("mimi.seanet.s{}", s);
        stages.push(SeaneStage {
            stride,
            in_c,
            mid_c,
            out_c,
            res1_w: mat(g, src, ops, &format!("{}.res1.weight", p), &[(3 * in_c) as u64, mid_c as u64], mid_c, 3 * in_c)?,
            res1_b: vecw(g, src, ops, &format!("{}.res1.bias", p), mid_c)?,
            res2_w: mat(g, src, ops, &format!("{}.res2.weight", p), &[mid_c as u64, in_c as u64], in_c, mid_c)?,
            res2_b: vecw(g, src, ops, &format!("{}.res2.bias", p), in_c)?,
            down_w: mat(g, src, ops, &format!("{}.down.weight", p), &[(down_k * in_c) as u64, out_c as u64], out_c, down_k * in_c)?,
            down_b: vecw(g, src, ops, &format!("{}.down.bias", p), out_c)?,
        });
    }
    let conv_last_w = mat(g, src, ops, "mimi.seanet.conv_last.weight", &[3 * 1024, mimi_dim as u64], mimi_dim, 3 * 1024)?;
    let conv_last_b = vecw(g, src, ops, "mimi.seanet.conv_last.bias", mimi_dim)?;

    // Mimi 8-layer encoder transformer
    let md64 = mimi_dim as u64;
    let mff64 = mimi_d_ff as u64;
    let mut enc_layers = Vec::with_capacity(mimi_layers);
    for li in 0..mimi_layers {
        let p = format!("mimi.enc.{}", li);
        enc_layers.push(MimiEncLayer {
            norm1_w: vecw(g, src, ops, &format!("{}.norm1.weight", p), mimi_dim)?,
            norm1_b: vecw(g, src, ops, &format!("{}.norm1.bias", p), mimi_dim)?,
            attn_qkv: mat(g, src, ops, &format!("{}.attn_qkv.weight", p), &[md64, 3 * md64], 3 * mimi_dim, mimi_dim)?,
            attn_out: mat(g, src, ops, &format!("{}.attn_out.weight", p), &[md64, md64], mimi_dim, mimi_dim)?,
            norm2_w: vecw(g, src, ops, &format!("{}.norm2.weight", p), mimi_dim)?,
            norm2_b: vecw(g, src, ops, &format!("{}.norm2.bias", p), mimi_dim)?,
            ffn_up: mat(g, src, ops, &format!("{}.ffn_up.weight", p), &[md64, mff64], mimi_d_ff, mimi_dim)?,
            ffn_down: mat(g, src, ops, &format!("{}.ffn_down.weight", p), &[mff64, md64], mimi_dim, mimi_d_ff)?,
        });
    }

    // Mimi downsample (k=4, s=2)
    let downsample_w = mat(g, src, ops, "mimi.downsample.weight", &[4 * md64, md64], mimi_dim, 4 * mimi_dim)?;

    // Mimi SplitRVQ
    let rd64 = rvq_dim as u64;
    let cb64 = codebook_size as u64;
    let rvq_first_proj = mat(g, src, ops, "mimi.rvq_first.in_proj.weight", &[md64, rd64], rvq_dim, mimi_dim)?;
    let rvq_rest_proj = mat(g, src, ops, "mimi.rvq_rest.in_proj.weight", &[md64, rd64], rvq_dim, mimi_dim)?;
    let mut rvq_cb = Vec::with_capacity(n_q);
    let mut rvq_bias = Vec::with_capacity(n_q);
    let mut rvq_rest_host = Vec::with_capacity(n_q.saturating_sub(1));
    for q in 0..n_q {
        let cb_name = format!("mimi.rvq.{}.codebook", q);
        rvq_cb.push(mat(g, src, ops, &cb_name, &[rd64, cb64], codebook_size, rvq_dim)?);
        rvq_bias.push(vecw(g, src, ops, &format!("mimi.rvq.{}.bias", q), codebook_size)?);
        if q >= 1 {
            rvq_rest_host.push(HostRows::from_gguf(g, src, &cb_name, codebook_size, rvq_dim)?);
        }
    }

    let mimi = MimiEncoder {
        dim: mimi_dim,
        n_layers: mimi_layers,
        n_heads: mimi_heads,
        dk: mimi_dk,
        d_ff: mimi_d_ff,
        context: mimi_context,
        rope_theta: mimi_rope_theta,
        n_q,
        rvq_dim,
        codebook_size,
        conv0_w,
        conv0_b,
        stages,
        conv_last_w,
        conv_last_b,
        enc_layers,
        downsample_w,
        rvq_first_proj,
        rvq_rest_proj,
        rvq_cb,
        rvq_bias,
        rvq_rest_host,
    };

    // LM embeddings on host (avoids ~160 MB of lookup tables in VRAM)
    let text_emb = HostRows::from_gguf(g, src, "lm.text_emb.weight", text_card + 1, dim)?;
    let mut audio_embs = Vec::with_capacity(n_q);
    for q in 0..n_q {
        audio_embs.push(HostRows::from_gguf(g, src, &format!("lm.emb.{}.weight", q), audio_card + 1, dim)?);
    }

    // LM transformer layers
    let d64 = dim as u64;
    let ff64 = d_ff as u64;
    let mut layers = Vec::with_capacity(n_layers);
    for li in 0..n_layers {
        let p = format!("lm.blk.{}", li);
        layers.push(LmLayer {
            norm1: vecw(g, src, ops, &format!("{}.norm1.weight", p), dim)?,
            attn_qkv: mat(g, src, ops, &format!("{}.attn_qkv.weight", p), &[d64, 3 * d64], 3 * dim, dim)?,
            attn_out: mat(g, src, ops, &format!("{}.attn_out.weight", p), &[d64, d64], dim, dim)?,
            norm2: vecw(g, src, ops, &format!("{}.norm2.weight", p), dim)?,
            ffn_in: mat(g, src, ops, &format!("{}.ffn_in.weight", p), &[d64, 2 * ff64], 2 * d_ff, dim)?,
            ffn_out: mat(g, src, ops, &format!("{}.ffn_out.weight", p), &[ff64, d64], dim, d_ff)?,
        });
    }
    let out_norm = vecw(g, src, ops, "lm.out_norm.weight", dim)?;
    let text_linear = mat(g, src, ops, "lm.text_linear.weight", &[d64, text_card as u64], text_card, dim)?;

    Ok(KyutaiStt {
        sample_rate,
        frame_size,
        frame_rate,
        audio_delay_s,
        silence_prefix_s,
        mimi,
        dim,
        n_layers,
        n_heads,
        dk,
        d_ff,
        context,
        rope_theta,
        rms_eps,
        text_card,
        audio_card,
        text_padding_id,
        end_of_padding_id,
        text_emb,
        audio_embs,
        layers,
        out_norm,
        text_linear,
        vocab,
    })
}

/// Windowed-sinc polyphase resampler from 16 kHz to 24 kHz (exact ratio 3:2).
/// Phase 0 preserves input samples directly; phases 1 and 2 use a 16-tap
/// Blackman-windowed sinc filter normalized for unity DC gain.
pub fn resample_16k_to_24k(pcm_16k: &[f32]) -> Vec<f32> {
    if pcm_16k.is_empty() {
        return Vec::new();
    }
    const RADIUS: isize = 8;
    const TAPS: usize = (2 * RADIUS) as usize; // 16 taps: offsets -7..=8
    let make_phase = |frac: f64| -> [f32; TAPS] {
        let mut h = [0.0f64; TAPS];
        let mut sum = 0.0f64;
        for (i, slot) in h.iter_mut().enumerate() {
            let offset = (i as isize - (RADIUS - 1)) as f64; // -7..=8
            let x = frac - offset;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                let px = std::f64::consts::PI * x;
                px.sin() / px
            };
            // Blackman window over [-RADIUS, RADIUS]
            let u = (x + RADIUS as f64) / (2.0 * RADIUS as f64);
            let win = if (0.0..=1.0).contains(&u) {
                let a = 2.0 * std::f64::consts::PI * u;
                0.42 - 0.5 * a.cos() + 0.08 * (2.0 * a).cos()
            } else {
                0.0
            };
            *slot = sinc * win;
            sum += *slot;
        }
        let mut out = [0.0f32; TAPS];
        for i in 0..TAPS {
            out[i] = (h[i] / sum) as f32;
        }
        out
    };
    // j = 3k + 1 -> t = 2k + 2/3 -> floor(t) = 2k, frac = 2/3
    let h_p1 = make_phase(2.0 / 3.0);
    // j = 3k + 2 -> t = 2k + 4/3 = (2k + 1) + 1/3 -> floor(t) = 2k + 1, frac = 1/3
    let h_p2 = make_phase(1.0 / 3.0);

    let n_in = pcm_16k.len();
    let n_out = (n_in * 3) / 2;
    let mut out = vec![0.0f32; n_out];
    let n_in_i = n_in as isize;
    for j in 0..n_out {
        let group = j / 3;
        match j % 3 {
            0 => {
                let idx = 2 * group;
                out[j] = if idx < n_in { pcm_16k[idx] } else { 0.0 };
            }
            1 => {
                let center = (2 * group) as isize;
                let mut acc = 0.0f32;
                for i in 0..TAPS {
                    let s = center + (i as isize - (RADIUS - 1));
                    if s >= 0 && s < n_in_i {
                        acc += pcm_16k[s as usize] * h_p1[i];
                    }
                }
                out[j] = acc;
            }
            _ => {
                let center = (2 * group + 1) as isize;
                let mut acc = 0.0f32;
                for i in 0..TAPS {
                    let s = center + (i as isize - (RADIUS - 1));
                    if s >= 0 && s < n_in_i {
                        acc += pcm_16k[s as usize] * h_p2[i];
                    }
                }
                out[j] = acc;
            }
        }
    }
    out
}

fn elu_inplace(v: &mut [f32]) {
    for x in v.iter_mut() {
        if *x < 0.0 {
            *x = x.exp() - 1.0;
        }
    }
}

fn fill_rope_table(rows: usize, dk: usize, theta: f64, out: &mut [f32]) {
    let half = dk / 2;
    let mut freqs = vec![0.0f64; half];
    let scale = -theta.ln() * 2.0 / (dk as f64);
    for e in 0..half {
        freqs[e] = ((e as f64) * scale).exp();
    }
    for t in 0..rows {
        let base = t * dk;
        let tf = t as f64;
        for e in 0..half {
            let ang = tf * freqs[e];
            out[base + e] = ang.cos() as f32;
            out[base + half + e] = ang.sin() as f32;
        }
    }
}

struct SeaneState {
    conv0: Vec<f32>,
    res1: Vec<Vec<f32>>,
    down: Vec<Vec<f32>>,
    conv_last: Vec<f32>,
}

impl SeaneState {
    fn new(mimi: &MimiEncoder) -> Self {
        let mut res1 = Vec::with_capacity(mimi.stages.len());
        let mut down = Vec::with_capacity(mimi.stages.len());
        for st in &mimi.stages {
            res1.push(vec![0.0f32; 2 * st.in_c]); // k=3, s=1 -> pad=2
            down.push(vec![0.0f32; st.stride * st.in_c]); // k=2*s, s=s -> pad=s
        }
        SeaneState {
            conv0: vec![0.0f32; 6],          // k=7, s=1, c=1 -> pad=6
            res1,
            down,
            conv_last: vec![0.0f32; 2 * 1024], // k=3, s=1, c=1024 -> pad=2
        }
    }
}

/// Run one causal 1-D convolution on `[t_in, in_c]` with left overlap state `prev`
/// (`pad_l * in_c` floats), updating `prev` for the next chunk and returning `[t_out, out_c]`.
fn causal_conv1d(
    ops: &mut dyn Ops,
    conv_in: Buf,
    unfold_buf: Buf,
    conv_out: Buf,
    x: &[f32],
    prev: &mut [f32],
    t_in: usize,
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    w: &Weight,
    b: &Weight,
    in_scratch: &mut Vec<f32>,
    out_host: &mut Vec<f32>,
) -> Result<usize, EngineError> {
    let pad_l = k - stride;
    let total_t = t_in + pad_l;
    let t_out = t_in / stride;
    in_scratch.resize(total_t * in_c, 0.0);
    if pad_l > 0 {
        let p_len = pad_l * in_c;
        in_scratch[..p_len].copy_from_slice(prev);
        in_scratch[p_len..].copy_from_slice(&x[..t_in * in_c]);
        prev.copy_from_slice(&in_scratch[total_t * in_c - p_len..total_t * in_c]);
    } else {
        in_scratch.copy_from_slice(&x[..t_in * in_c]);
    }
    ops.upload(conv_in, in_scratch)?;
    if k == 1 && stride == 1 {
        ops.matmul(conv_in, w, Some(b), conv_out, t_out, Act::None, 0.0);
    } else {
        ops.unfold1d(conv_in, unfold_buf, total_t, in_c, k, stride, 0, false);
        ops.matmul(unfold_buf, w, Some(b), conv_out, t_out, Act::None, 0.0);
    }
    out_host.resize(t_out * out_c, 0.0);
    ops.read(conv_out, out_host)?;
    Ok(t_out)
}

impl KyutaiStt {
    /// Prepare 24 kHz audio padded with prefix silence, frame alignment, and
    /// suffix silence (`ceil(audio_delay_s * frame_rate)` frames).
    /// Returns `(pcm_24k, n_frames, n_prefix_frames)`.
    pub fn prepare_audio(&self, pcm_16k: &[f32]) -> (Vec<f32>, usize, usize) {
        let pcm_24k = resample_16k_to_24k(pcm_16k);
        let n_prefix = (self.silence_prefix_s * self.frame_rate).ceil().max(0.0) as usize;
        let n_suffix = (self.audio_delay_s * self.frame_rate).ceil().max(0.0) as usize;
        let rem = pcm_24k.len() % self.frame_size;
        let pad_align = if rem == 0 { 0 } else { self.frame_size - rem };
        let audio_frames = (pcm_24k.len() + pad_align) / self.frame_size;
        let n_frames = n_prefix + audio_frames + n_suffix;
        let mut out = vec![0.0f32; n_frames * self.frame_size];
        let start = n_prefix * self.frame_size;
        out[start..start + pcm_24k.len()].copy_from_slice(&pcm_24k);
        (out, n_frames, n_prefix)
    }

    /// Encode 24 kHz padded audio (`n_frames * frame_size` samples) into
    /// `[n_q][n_frames]` Mimi discrete audio tokens.
    pub fn encode_mimi(&self, ops: &mut dyn Ops, pcm_24k: &[f32], n_frames: usize) -> Result<Vec<Vec<usize>>, EngineError> {
        let t_25 = n_frames * 2;
        let arena: ArenaId = ops.arena_create();
        let res = self.encode_mimi_in_arena(ops, arena, pcm_24k, n_frames, t_25);
        ops.arena_free(arena);
        res
    }

    fn encode_mimi_in_arena(
        &self,
        ops: &mut dyn Ops,
        arena: ArenaId,
        pcm_24k: &[f32],
        n_frames: usize,
        t_25: usize,
    ) -> Result<Vec<Vec<usize>>, EngineError> {
        let mimi = &self.mimi;
        // --- Stage 1: SEANet causal conv encoder (chunked for bounded memory) ---
        let conv_in = ops.buffer(arena, (SEANET_CHUNK_SAMPLES + 6) * 64)?;
        let conv_out = ops.buffer(arena, SEANET_CHUNK_SAMPLES * 64)?;
        let unfold_buf = ops.buffer(arena, SEANET_CHUNK_SAMPLES * 3 * 64)?;

        let mut state = SeaneState::new(mimi);
        let mut in_scratch = Vec::new();
        let mut x_host = Vec::new();
        let mut r_host = Vec::new();
        let mut r2_host = Vec::new();
        let mut feat_25 = Vec::with_capacity(t_25 * mimi.dim);

        let mut frame_off = 0;
        while frame_off < n_frames {
            let chunk_f = (n_frames - frame_off).min(SEANET_CHUNK_FRAMES);
            let s0 = frame_off * self.frame_size;
            let s1 = (frame_off + chunk_f) * self.frame_size;
            let t0 = s1 - s0;

            // conv0: causal Conv1d(1 -> 64, k=7, s=1) on host
            in_scratch.resize(t0 + 6, 0.0);
            in_scratch[..6].copy_from_slice(&state.conv0);
            in_scratch[6..].copy_from_slice(&pcm_24k[s0..s1]);
            state.conv0.copy_from_slice(&in_scratch[t0..t0 + 6]);
            x_host.resize(t0 * 64, 0.0);
            for t in 0..t0 {
                let win = &in_scratch[t..t + 7];
                let out_row = &mut x_host[t * 64..(t + 1) * 64];
                for oc in 0..64 {
                    let w_row = &mimi.conv0_w[oc * 7..(oc + 1) * 7];
                    let mut acc = mimi.conv0_b[oc];
                    for q in 0..7 {
                        acc += win[q] * w_row[q];
                    }
                    out_row[oc] = acc;
                }
            }
            let mut t_cur = t0;

            for (si, st) in mimi.stages.iter().enumerate() {
                // Residual branch: ELU -> conv(k=3) -> ELU -> conv(k=1)
                r_host.resize(x_host.len(), 0.0);
                r_host.copy_from_slice(&x_host);
                elu_inplace(&mut r_host);
                causal_conv1d(
                    ops, conv_in, unfold_buf, conv_out, &r_host, &mut state.res1[si],
                    t_cur, st.in_c, st.mid_c, 3, 1, &st.res1_w, &st.res1_b, &mut in_scratch, &mut r2_host,
                )?;
                elu_inplace(&mut r2_host);
                causal_conv1d(
                    ops, conv_in, unfold_buf, conv_out, &r2_host, &mut [],
                    t_cur, st.mid_c, st.in_c, 1, 1, &st.res2_w, &st.res2_b, &mut in_scratch, &mut r_host,
                )?;
                for i in 0..x_host.len() {
                    x_host[i] += r_host[i];
                }
                // Downsample: ELU -> conv(k=2*stride, stride=stride)
                elu_inplace(&mut x_host);
                t_cur = causal_conv1d(
                    ops, conv_in, unfold_buf, conv_out, &x_host, &mut state.down[si],
                    t_cur, st.in_c, st.out_c, 2 * st.stride, st.stride, &st.down_w, &st.down_b, &mut in_scratch, &mut r_host,
                )?;
                std::mem::swap(&mut x_host, &mut r_host);
            }

            elu_inplace(&mut x_host);
            causal_conv1d(
                ops, conv_in, unfold_buf, conv_out, &x_host, &mut state.conv_last,
                t_cur, 1024, mimi.dim, 3, 1, &mimi.conv_last_w, &mimi.conv_last_b, &mut in_scratch, &mut r_host,
            )?;
            feat_25.extend_from_slice(&r_host);
            frame_off += chunk_f;
        }

        // --- Stage 2: Mimi 8-layer causal Transformer at 25 Hz ---
        let d = mimi.dim;
        let x = ops.buffer(arena, t_25 * d)?;
        let h = ops.buffer(arena, t_25 * d)?;
        let qkv = ops.buffer(arena, t_25 * 3 * d)?;
        let q = ops.buffer(arena, t_25 * d)?;
        let k = ops.buffer(arena, t_25 * d)?;
        let v = ops.buffer(arena, t_25 * d)?;
        let att = ops.buffer(arena, t_25 * d)?;
        let ff = ops.buffer(arena, t_25 * mimi.d_ff)?;
        let rope_buf = ops.buffer(arena, t_25 * mimi.dk)?;

        let mut rope_host = vec![0.0f32; t_25 * mimi.dk];
        fill_rope_table(t_25, mimi.dk, mimi.rope_theta, &mut rope_host);
        ops.upload(rope_buf, &rope_host)?;
        ops.upload(x, &feat_25)?;

        let first_win = t_25.min(mimi.context);
        for layer in &mimi.enc_layers {
            ops.layer_norm(x, h, t_25, d, &layer.norm1_w, &layer.norm1_b, 1e-5);
            ops.matmul(h, &layer.attn_qkv, None, qkv, t_25, Act::None, 0.0);
            ops.copy_cols(qkv, q, t_25, d, 3 * d, d, 0);
            ops.copy_cols(qkv.view(d), k, t_25, d, 3 * d, d, 0);
            ops.copy_cols(qkv.view(2 * d), v, t_25, d, 3 * d, d, 0);
            ops.rope_interleaved(q, q, t_25, mimi.n_heads, mimi.dk, rope_buf);
            ops.rope_interleaved(k, k, t_25, mimi.n_heads, mimi.dk, rope_buf);
            ops.mha(q, d, k, v, d, att, first_win, first_win, mimi.n_heads, mimi.dk, Some(0));
            for r in first_win..t_25 {
                let s = r + 1 - mimi.context;
                ops.mha(
                    q.view(r * d), d,
                    k.view(s * d), v.view(s * d), d,
                    att.view(r * d), 1, mimi.context, mimi.n_heads, mimi.dk, None,
                );
            }
            ops.matmul(att, &layer.attn_out, None, x, t_25, Act::None, 1.0);

            ops.layer_norm(x, h, t_25, d, &layer.norm2_w, &layer.norm2_b, 1e-5);
            ops.matmul(h, &layer.ffn_up, None, ff, t_25, Act::Gelu, 0.0);
            ops.matmul(ff, &layer.ffn_down, None, x, t_25, Act::None, 1.0);
        }

        // --- Stage 3: Downsample 25 Hz -> 12.5 Hz (k=4, s=2, replicate left pad = 2) ---
        let ds_in = ops.buffer(arena, (t_25 + 2) * d)?;
        let ds_unfold = ops.buffer(arena, n_frames * 4 * d)?;
        let ds_out = ops.buffer(arena, n_frames * d)?;
        ops.copy(x, ds_in, d)?;
        ops.copy(x, ds_in.view(d), d)?;
        ops.copy(x, ds_in.view(2 * d), t_25 * d)?;
        ops.unfold1d(ds_in, ds_unfold, t_25 + 2, d, 4, 2, 0, false);
        ops.matmul(ds_unfold, &mimi.downsample_w, None, ds_out, n_frames, Act::None, 0.0);

        // --- Stage 4: SplitRVQ (1 semantic + 31 acoustic codebooks) ---
        let rvq_z = ops.buffer(arena, n_frames * mimi.rvq_dim)?;
        let rvq_scores = ops.buffer(arena, n_frames * mimi.codebook_size)?;
        let rvq_best = ops.buffer(arena, 2 * n_frames)?;
        let mut best_host = vec![0.0f32; 2 * n_frames];
        let mut codes = vec![vec![0usize; n_frames]; mimi.n_q];

        // Codebook 0 (semantic)
        ops.matmul(ds_out, &mimi.rvq_first_proj, None, rvq_z, n_frames, Act::None, 0.0);
        ops.matmul(rvq_z, &mimi.rvq_cb[0], Some(&mimi.rvq_bias[0]), rvq_scores, n_frames, Act::None, 0.0);
        ops.argmax_rows(rvq_scores, rvq_best, n_frames, mimi.codebook_size);
        ops.read(rvq_best, &mut best_host)?;
        for t in 0..n_frames {
            codes[0][t] = best_host[2 * t] as usize;
        }

        // Codebooks 1..n_q (acoustic residual VQ)
        if mimi.n_q > 1 {
            ops.matmul(ds_out, &mimi.rvq_rest_proj, None, rvq_z, n_frames, Act::None, 0.0);
            let mut res_host = vec![0.0f32; n_frames * mimi.rvq_dim];
            ops.read(rvq_z, &mut res_host)?;
            let mut cb_row = vec![0.0f32; mimi.rvq_dim];
            for q in 1..mimi.n_q {
                if q > 1 {
                    ops.upload(rvq_z, &res_host)?;
                }
                ops.matmul(rvq_z, &mimi.rvq_cb[q], Some(&mimi.rvq_bias[q]), rvq_scores, n_frames, Act::None, 0.0);
                ops.argmax_rows(rvq_scores, rvq_best, n_frames, mimi.codebook_size);
                ops.read(rvq_best, &mut best_host)?;
                for t in 0..n_frames {
                    let idx = best_host[2 * t] as usize;
                    codes[q][t] = idx;
                    if q + 1 < mimi.n_q {
                        mimi.rvq_rest_host[q - 1].row(idx, &mut cb_row);
                        let row = &mut res_host[t * mimi.rvq_dim..(t + 1) * mimi.rvq_dim];
                        for c in 0..mimi.rvq_dim {
                            row[c] -= cb_row[c];
                        }
                    }
                }
            }
        }

        Ok(codes)
    }

    /// Run the delayed-streams Transformer LM autoregressively over `[n_q][n_frames]`
    /// audio codes and return the per-frame predicted text token IDs.
    pub fn decode_lm(&self, ops: &mut dyn Ops, codes: &[Vec<usize>]) -> Result<Vec<usize>, EngineError> {
        let n_frames = codes.first().map(|c| c.len()).unwrap_or(0);
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let arena: ArenaId = ops.arena_create();
        let res = self.decode_lm_in_arena(ops, arena, codes, n_frames);
        ops.arena_free(arena);
        res
    }

    fn decode_lm_in_arena(
        &self,
        ops: &mut dyn Ops,
        arena: ArenaId,
        codes: &[Vec<usize>],
        n_frames: usize,
    ) -> Result<Vec<usize>, EngineError> {
        let d = self.dim;
        let cap_kv = n_frames.min(self.context);
        let x = ops.buffer(arena, d)?;
        let h = ops.buffer(arena, d)?;
        let qkv = ops.buffer(arena, 3 * d)?;
        let q_rot = ops.buffer(arena, d)?;
        let att = ops.buffer(arena, d)?;
        let ff_big = ops.buffer(arena, 2 * self.d_ff)?;
        let ff = ops.buffer(arena, self.d_ff)?;
        // +1 for GPU argmax kernel requirement
        let logits = ops.buffer(arena, self.text_card + 1)?;
        let rope_buf = ops.buffer(arena, n_frames * self.dk)?;

        let mut k_cache = Vec::with_capacity(self.n_layers);
        let mut v_cache = Vec::with_capacity(self.n_layers);
        for _ in 0..self.n_layers {
            k_cache.push(ops.buffer(arena, cap_kv * d)?);
            v_cache.push(ops.buffer(arena, cap_kv * d)?);
        }

        let mut rope_host = vec![0.0f32; n_frames * self.dk];
        fill_rope_table(n_frames, self.dk, self.rope_theta, &mut rope_host);
        ops.upload(rope_buf, &rope_host)?;

        let mut x_host = vec![0.0f32; d];
        let mut emb_tmp = vec![0.0f32; d];
        let mut text_tokens = Vec::with_capacity(n_frames);
        let mut prev_text = self.text_card; // text_initial_token_id

        for t in 0..n_frames {
            if t == 0 {
                self.text_emb.row(self.text_card, &mut x_host);
                for q in 0..self.mimi.n_q {
                    self.audio_embs[q].row(self.audio_card, &mut emb_tmp);
                    for i in 0..d {
                        x_host[i] += emb_tmp[i];
                    }
                }
            } else {
                self.text_emb.row(prev_text, &mut x_host);
                for q in 0..self.mimi.n_q {
                    self.audio_embs[q].row(codes[q][t], &mut emb_tmp);
                    for i in 0..d {
                        x_host[i] += emb_tmp[i];
                    }
                }
            }
            ops.upload(x, &x_host)?;

            let slot = t % cap_kv;
            let n_kv = (t + 1).min(cap_kv);
            let rope_t = rope_buf.view(t * self.dk);

            for (li, layer) in self.layers.iter().enumerate() {
                ops.rms_norm(x, h, 1, d, &layer.norm1, self.rms_eps);
                ops.matmul(h, &layer.attn_qkv, None, qkv, 1, Act::None, 0.0);
                ops.rope_interleaved(qkv, q_rot, 1, self.n_heads, self.dk, rope_t);
                ops.rope_interleaved(qkv.view(d), k_cache[li].view(slot * d), 1, self.n_heads, self.dk, rope_t);
                ops.copy(qkv.view(2 * d), v_cache[li].view(slot * d), d)?;
                ops.mha(q_rot, d, k_cache[li], v_cache[li], d, att, 1, n_kv, self.n_heads, self.dk, None);
                ops.matmul(att, &layer.attn_out, None, x, 1, Act::None, 1.0);

                ops.rms_norm(x, h, 1, d, &layer.norm2, self.rms_eps);
                ops.matmul(h, &layer.ffn_in, None, ff_big, 1, Act::None, 0.0);
                ops.swiglu(ff_big, ff, 1, self.d_ff);
                ops.matmul(ff, &layer.ffn_out, None, x, 1, Act::None, 1.0);
            }

            ops.rms_norm(x, h, 1, d, &self.out_norm, self.rms_eps);
            ops.matmul(h, &self.text_linear, None, logits, 1, Act::None, 0.0);
            let tok = ops.argmax(logits, self.text_card)?;
            text_tokens.push(tok);
            prev_text = tok;
        }

        Ok(text_tokens)
    }

    /// Decode per-frame text tokens into clean text, emitted non-padding token IDs,
    /// and word-level timestamps derived from `end_of_padding_id` boundaries.
    pub fn decode_tokens(&self, frame_tokens: &[usize], n_prefix_frames: usize) -> Output {
        let mut emitted = Vec::new();
        for &tok in frame_tokens {
            if tok != self.end_of_padding_id && tok != self.text_padding_id && tok < self.vocab.len() {
                emitted.push(tok);
            }
        }
        let text = detokenize(&self.vocab, &emitted);

        // Word-level timestamps from end_of_padding boundaries
        let offset_ms = ((n_prefix_frames as f64 / self.frame_rate as f64) + self.audio_delay_s as f64) * 1000.0;
        let frame_ms = 1000.0 / self.frame_rate as f64;
        let mut boundaries: Vec<usize> = Vec::new();
        for (i, &tok) in frame_tokens.iter().enumerate() {
            if tok == self.end_of_padding_id {
                boundaries.push(i);
            }
        }
        let mut words = Vec::new();
        let push_seg = |words: &mut Vec<Word>, start: usize, end: usize| {
            let seg_toks: Vec<usize> = frame_tokens[start..end]
                .iter()
                .copied()
                .filter(|&t| t != self.end_of_padding_id && t != self.text_padding_id && t < self.vocab.len())
                .collect();
            if seg_toks.is_empty() {
                return;
            }
            let seg_text = detokenize(&self.vocab, &seg_toks);
            if seg_text.is_empty() {
                return;
            }
            let t0_ms = ((start as f64 * frame_ms) - offset_ms).max(0.0).round() as i64;
            let t1_ms = ((end as f64 * frame_ms) - offset_ms).max(t0_ms as f64).round() as i64;
            words.push(Word { text: seg_text, t0_ms, t1_ms });
        };
        if !boundaries.is_empty() {
            for b in boundaries.windows(2) {
                push_seg(&mut words, b[0] + 1, b[1]);
            }
            let last_start = boundaries[boundaries.len() - 1] + 1;
            let last_end = frame_tokens.len().min(last_start + self.frame_rate.ceil() as usize);
            if last_start < last_end {
                push_seg(&mut words, last_start, last_end);
            }
        }

        Output { text, tokens: emitted, words }
    }

    /// End-to-end transcription of 16 kHz mono f32 PCM.
    pub fn transcribe(&self, ops: &mut dyn Ops, pcm_16k: &[f32]) -> Result<Output, EngineError> {
        let (pcm_24k, n_frames, n_prefix) = self.prepare_audio(pcm_16k);
        let codes = self.encode_mimi(ops, &pcm_24k, n_frames)?;
        let frame_tokens = self.decode_lm(ops, &codes)?;
        Ok(self.decode_tokens(&frame_tokens, n_prefix))
    }
}

/// Detokenize SentencePiece token IDs into UTF-8 text (handling `▁` word spaces
/// and `<0xXX>` byte fallback pieces).
pub fn detokenize(vocab: &[String], tokens: &[usize]) -> String {
    let mut bytes: Vec<u8> = Vec::new();
    for &id in tokens {
        let Some(p) = vocab.get(id) else { continue };
        if p.starts_with("<0x") && p.ends_with('>') && p.len() == 6 {
            if let Ok(b) = u8::from_str_radix(&p[3..5], 16) {
                bytes.push(b);
                continue;
            }
        }
        if p == "<unk>" || p == "<s>" || p == "</s>" || p == "<pad>" {
            continue;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampler_preserves_dc_and_length() {
        let pcm = vec![0.5f32; 1600];
        let out = resample_16k_to_24k(&pcm);
        assert_eq!(out.len(), 2400);
        // Interior samples (away from boundary zero-padding) should be ~0.5.
        for &v in &out[30..2370] {
            assert!((v - 0.5).abs() < 1e-5, "expected 0.5, got {}", v);
        }
    }

    #[test]
    fn resampler_preserves_sine_frequency() {
        let sr_in = 16000.0f64;
        let sr_out = 24000.0f64;
        let freq = 440.0f64;
        let pcm: Vec<f32> = (0..1600).map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sr_in).sin() as f32).collect();
        let out = resample_16k_to_24k(&pcm);
        assert_eq!(out.len(), 2400);
        let mut max_err = 0.0f32;
        for j in 30..2370 {
            let expected = (2.0 * std::f64::consts::PI * freq * j as f64 / sr_out).sin() as f32;
            max_err = max_err.max((out[j] - expected).abs());
        }
        assert!(max_err < 1e-3, "sine resampler max_err={}", max_err);
    }

    #[test]
    fn detokenize_sentencepiece_pieces() {
        let vocab = vec![
            String::from("<unk>"),
            String::from("<s>"),
            String::from("</s>"),
            String::from("<pad>"),
            String::from("\u{2581}Hello"),
            String::from("\u{2581}world"),
            String::from("."),
            String::from("<0x21>"),
        ];
        assert_eq!(detokenize(&vocab, &[4, 5, 6, 7]), "Hello world.!");
    }

    #[test]
    fn real_model_transcribe_if_configured() {
        let Ok(gguf_path) = std::env::var("VOXASR_TEST_KYUTAI_STT_GGUF") else { return };
        let Ok(wav_path) = std::env::var("VOXASR_TEST_WAV") else { return };
        let src = crate::gguf::FileSource::open(&gguf_path).expect("open gguf");
        let g = crate::gguf::read_header(&src).expect("read gguf header");
        let par: std::sync::Arc<dyn crate::par::Parallel> = std::sync::Arc::new(crate::par::Scoped(4));
        let mut loader = crate::cpu::CpuLoader::new(par.clone());
        let model = load(&g, &src, &mut loader).expect("load kyutai_stt");
        let mut ops = crate::cpu::CpuOps::new(loader.finish(), &crate::kernels::PORTABLE, par);
        let wav_bytes = std::fs::read(&wav_path).expect("read wav file");
        let pcm = crate::wav::parse(&wav_bytes).expect("parse wav");
        let clip = &pcm[..pcm.len().min(16000 * 8)];
        let out = model.transcribe(&mut ops, clip).expect("transcribe");
        assert!(!out.text.is_empty(), "empty transcript");
    }
}
