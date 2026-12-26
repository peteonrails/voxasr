//! Qwen3-ASR (`general.architecture = qwen3_asr`): Whisper 128-mel frontend,
//! chunked 3-layer Conv2d 8x subsampler, windowed AuT Transformer encoder with
//! sinusoidal position embeddings, 2-layer GELU projector, and a pre-RMSNorm
//! Qwen3 GQA LLM decoder with per-head QK-RMSNorm, NeoX RoPE, SwiGLU FFNs,
//! and KV-cached greedy decoding.

use crate::cohere::HostRows;
use crate::cohere_v2::rope_table;
use crate::gguf::{Gguf, TensorSource};
use crate::load::{host, key_usize, mat, vecw};
use crate::ops::{s2_len, Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};
use crate::par::Parallel;
use crate::whisper_mel::{self, Mel, Tables};

const PREFILL_CHUNK: usize = 128;

pub struct EncLayer {
    pub attn_ln_w: Weight,
    pub attn_ln_b: Weight,
    pub attn_qkv: Weight,
    pub attn_qkv_b: Weight,
    pub attn_out: Weight,
    pub attn_out_b: Weight,
    pub ffn_ln_w: Weight,
    pub ffn_ln_b: Weight,
    pub ffn_fc1: Weight,
    pub ffn_fc1_b: Weight,
    pub ffn_fc2: Weight,
    pub ffn_fc2_b: Weight,
}

pub struct DecLayer {
    pub attn_norm: Weight,
    pub q: Weight,
    pub k: Weight,
    pub v: Weight,
    pub o: Weight,
    pub q_norm: Weight,
    pub k_norm: Weight,
    pub ffn_norm: Weight,
    pub ffn_gate_up: Weight,
    pub ffn_down: Weight,
}

pub struct Qwen3Asr {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub mel_filters: Vec<f32>,
    pub mel_tables: Tables,

    pub enc_d: usize,
    pub enc_heads: usize,
    pub enc_dk: usize,
    pub enc_d_ff: usize,
    pub ds_hidden: usize,
    pub n_window: usize,
    pub n_window_infer: usize,
    pub max_source_pos: usize,
    pub enc_eps: f32,

    pub conv1_w: Weight,
    pub conv1_b: Weight,
    pub conv2_w: Weight,
    pub conv2_b: Weight,
    pub conv3_w: Weight,
    pub conv3_b: Weight,
    pub conv_out_w: Weight,
    pub enc_layers: Vec<EncLayer>,
    pub ln_post_w: Weight,
    pub ln_post_b: Weight,
    pub proj1_w: Weight,
    pub proj1_b: Weight,
    pub proj2_w: Weight,
    pub proj2_b: Weight,

    pub d: usize,
    pub d_ff: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dk: usize,
    pub dec_eps: f32,
    pub rope_theta: f64,
    pub vocab_n: usize,

    pub embed_rows: HostRows,
    pub lm_head: Weight,
    pub dec_layers: Vec<DecLayer>,
    pub dec_norm: Weight,

    pub prefix_ids: Vec<usize>,
    pub suffix_ids: Vec<usize>,
    pub eos_ids: Vec<usize>,
    pub asr_text_id: usize,
    pub vocab: Vec<String>,
}

pub struct Plan {
    pub arena: ArenaId,
    pub cap_mel: usize,
    pub cap_seq: usize,
    // Conv2d stem (one chunk of 2 * n_window mel frames)
    pub conv_in: Buf,
    pub u1: Buf,
    pub c1: Buf,
    pub u2: Buf,
    pub c2: Buf,
    pub u3: Buf,
    pub c3: Buf,
    pub chunk_out: Buf,
    pub sin_pos: Buf,
    // Encoder windowed attention block
    pub blk_x: Buf,
    pub blk_h: Buf,
    pub blk_qkv: Buf,
    pub blk_att: Buf,
    pub blk_ff: Buf,
    pub blk_proj: Buf,
    // Qwen3 LLM decoder
    pub k_cache: Vec<Buf>,
    pub v_cache: Vec<Buf>,
    pub dec_rope: Buf,
    pub dec_x: Buf,
    pub dec_h: Buf,
    pub dec_q: Buf,
    pub dec_q_norm: Buf,
    pub dec_k_tmp: Buf,
    pub dec_k_norm: Buf,
    pub dec_att: Buf,
    pub dec_ff_big: Buf,
    pub dec_ff: Buf,
    pub logits: Buf,
}

/// Output frames of a single chunk of length `len` (`<= 2 * n_window`) after
/// the 3 stride-2 Conv2d layers.
pub fn chunk_after_cnn_len(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        s2_len(s2_len(s2_len(len)))
    }
}

/// Total audio encoder output length for `n_mel` mel frames with chunk width
/// `chunk_w = 2 * n_window`.
pub fn after_cnn_len(n_mel: usize, chunk_w: usize) -> usize {
    let full = n_mel / chunk_w;
    let rem = n_mel % chunk_w;
    full * chunk_after_cnn_len(chunk_w) + chunk_after_cnn_len(rem)
}

/// Sinusoidal positional embedding `[len][channels]`: `sin` in first half,
/// `cos` in second half, matching `SinusoidsPositionEmbedding`.
pub fn sinusoid_pos_emb(len: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let log_inc = (10000.0f64).ln() / ((half - 1) as f64);
    let mut inv = vec![0.0f64; half];
    for i in 0..half {
        inv[i] = (-log_inc * (i as f64)).exp();
    }
    let mut out = vec![0.0f32; len * channels];
    for t in 0..len {
        let tf = t as f64;
        for i in 0..half {
            let a = tf * inv[i];
            out[t * channels + i] = a.sin() as f32;
            out[t * channels + half + i] = a.cos() as f32;
        }
    }
    out
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Qwen3Asr, String> {
    let arch = g.get_str("general.architecture")?;
    if arch != "qwen3_asr" {
        return Err(String::from("not a qwen3_asr model"));
    }
    let k = |s: &str| key_usize(g, &format!("qwen3_asr.{}", s));

    let sample_rate = k("audio.sample_rate").unwrap_or(16000);
    let n_fft = k("audio.n_fft").unwrap_or(400);
    let hop_length = k("audio.hop_length").unwrap_or(160);
    let n_mels = k("audio.num_mel_bins").unwrap_or(128);
    let n_bins = n_fft / 2 + 1;
    let mel_filters = host(g, src, "frontend.mel_filterbank", &[n_bins as u64, n_mels as u64])?;

    let enc_d = k("encoder.d_model")?;
    let enc_n_layers = k("encoder.n_layers")?;
    let enc_heads = k("encoder.n_heads")?;
    let enc_d_ff = k("encoder.d_ff")?;
    let ds_hidden = k("encoder.downsample_hidden_size")?;
    let enc_out_dim = k("encoder.output_dim")?;
    let n_window = k("encoder.n_window").unwrap_or(50);
    let n_window_infer = k("encoder.n_window_infer").unwrap_or(800);
    let max_source_pos = k("encoder.max_source_positions").unwrap_or(1500);
    let enc_eps = g.get_f64("qwen3_asr.encoder.layer_norm_eps").unwrap_or(1e-5) as f32;

    if enc_heads == 0 || enc_d % enc_heads != 0 || enc_d % 2 != 0 {
        return Err(String::from("bad qwen3_asr encoder hyperparameters"));
    }
    let enc_dk = enc_d / enc_heads;

    let d = k("decoder.hidden_size")?;
    let d_ff = k("decoder.intermediate_size")?;
    let dec_n_layers = k("decoder.n_layers")?;
    let heads = k("decoder.n_heads")?;
    let kv_heads = k("decoder.n_kv_heads")?;
    let dk = k("decoder.head_dim")?;
    let dec_eps = g.get_f64("qwen3_asr.decoder.rms_norm_eps").unwrap_or(1e-6) as f32;
    let rope_theta = g.get_f64("qwen3_asr.decoder.rope_theta").unwrap_or(1_000_000.0);
    let vocab_n = k("decoder.vocab_size")?;
    let tied = g.get_bool("qwen3_asr.decoder.tied_embeddings").unwrap_or(true);

    if enc_out_dim != d || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
        return Err(String::from("bad qwen3_asr decoder hyperparameters"));
    }

    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    if vocab.len() != vocab_n {
        return Err(format!("vocab length {} != vocab_size {}", vocab.len(), vocab_n));
    }

    let prefix_ids: Vec<usize> = g.get_ints("qwen3_asr.prompt.prefix_ids")?.into_iter().map(|v| v as usize).collect();
    let suffix_ids: Vec<usize> = g.get_ints("qwen3_asr.prompt.suffix_ids")?.into_iter().map(|v| v as usize).collect();
    let eos_ids: Vec<usize> = g.get_ints("qwen3_asr.prompt.eos_ids")?.into_iter().map(|v| v as usize).collect();
    let asr_text_id = k("prompt.asr_text_id")?;

    // Encoder conv2d stem
    let f3 = s2_len(s2_len(s2_len(n_mels)));
    let ds64 = ds_hidden as u64;
    let conv_in_2 = (9 * ds_hidden).div_ceil(8) * 8;
    let conv1_w = mat(g, src, ops, "enc.conv1.weight", &[16, ds64], ds_hidden, 16)?;
    let conv1_b = vecw(g, src, ops, "enc.conv1.bias", ds_hidden)?;
    let conv2_w = mat(g, src, ops, "enc.conv2.weight", &[conv_in_2 as u64, ds64], ds_hidden, conv_in_2)?;
    let conv2_b = vecw(g, src, ops, "enc.conv2.bias", ds_hidden)?;
    let conv3_w = mat(g, src, ops, "enc.conv3.weight", &[conv_in_2 as u64, ds64], ds_hidden, conv_in_2)?;
    let conv3_b = vecw(g, src, ops, "enc.conv3.bias", ds_hidden)?;
    let conv_out_in = f3 * ds_hidden;
    let enc_d64 = enc_d as u64;
    let conv_out_w = mat(g, src, ops, "enc.conv_out.weight", &[conv_out_in as u64, enc_d64], enc_d, conv_out_in)?;

    // Encoder Transformer layers
    let mut enc_layers = Vec::with_capacity(enc_n_layers);
    for i in 0..enc_n_layers {
        let p = |s: &str| format!("enc.blk.{}.{}", i, s);
        enc_layers.push(EncLayer {
            attn_ln_w: vecw(g, src, ops, &p("attn_ln.weight"), enc_d)?,
            attn_ln_b: vecw(g, src, ops, &p("attn_ln.bias"), enc_d)?,
            attn_qkv: mat(g, src, ops, &p("attn_qkv.weight"), &[enc_d64, 3 * enc_d64], 3 * enc_d, enc_d)?,
            attn_qkv_b: vecw(g, src, ops, &p("attn_qkv.bias"), 3 * enc_d)?,
            attn_out: mat(g, src, ops, &p("attn_out.weight"), &[enc_d64, enc_d64], enc_d, enc_d)?,
            attn_out_b: vecw(g, src, ops, &p("attn_out.bias"), enc_d)?,
            ffn_ln_w: vecw(g, src, ops, &p("ffn_ln.weight"), enc_d)?,
            ffn_ln_b: vecw(g, src, ops, &p("ffn_ln.bias"), enc_d)?,
            ffn_fc1: mat(g, src, ops, &p("ffn_fc1.weight"), &[enc_d64, enc_d_ff as u64], enc_d_ff, enc_d)?,
            ffn_fc1_b: vecw(g, src, ops, &p("ffn_fc1.bias"), enc_d_ff)?,
            ffn_fc2: mat(g, src, ops, &p("ffn_fc2.weight"), &[enc_d_ff as u64, enc_d64], enc_d, enc_d_ff)?,
            ffn_fc2_b: vecw(g, src, ops, &p("ffn_fc2.bias"), enc_d)?,
        });
    }

    let d64 = d as u64;
    let ln_post_w = vecw(g, src, ops, "enc.ln_post.weight", enc_d)?;
    let ln_post_b = vecw(g, src, ops, "enc.ln_post.bias", enc_d)?;
    let proj1_w = mat(g, src, ops, "enc.proj1.weight", &[enc_d64, enc_d64], enc_d, enc_d)?;
    let proj1_b = vecw(g, src, ops, "enc.proj1.bias", enc_d)?;
    let proj2_w = mat(g, src, ops, "enc.proj2.weight", &[enc_d64, d64], d, enc_d)?;
    let proj2_b = vecw(g, src, ops, "enc.proj2.bias", d)?;

    // Decoder weights
    let v64 = vocab_n as u64;
    let q_dim = heads * dk;
    let kv_dim = kv_heads * dk;
    let embed_rows = HostRows::from_gguf(g, src, "dec.embed.weight", vocab_n, d)?;
    let lm_head = if tied {
        mat(g, src, ops, "dec.embed.weight", &[d64, v64], vocab_n, d)?
    } else {
        mat(g, src, ops, "dec.lm_head.weight", &[d64, v64], vocab_n, d)?
    };
    let dec_norm = vecw(g, src, ops, "dec.norm.weight", d)?;

    let mut dec_layers = Vec::with_capacity(dec_n_layers);
    for i in 0..dec_n_layers {
        let p = |s: &str| format!("dec.blk.{}.{}", i, s);
        dec_layers.push(DecLayer {
            attn_norm: vecw(g, src, ops, &p("attn_norm.weight"), d)?,
            q: mat(g, src, ops, &p("attn_q.weight"), &[d64, q_dim as u64], q_dim, d)?,
            k: mat(g, src, ops, &p("attn_k.weight"), &[d64, kv_dim as u64], kv_dim, d)?,
            v: mat(g, src, ops, &p("attn_v.weight"), &[d64, kv_dim as u64], kv_dim, d)?,
            o: mat(g, src, ops, &p("attn_o.weight"), &[q_dim as u64, d64], d, q_dim)?,
            q_norm: vecw(g, src, ops, &p("attn_q_norm.weight"), dk)?,
            k_norm: vecw(g, src, ops, &p("attn_k_norm.weight"), dk)?,
            ffn_norm: vecw(g, src, ops, &p("ffn_norm.weight"), d)?,
            ffn_gate_up: mat(g, src, ops, &p("ffn_gate_up.weight"), &[d64, (2 * d_ff) as u64], 2 * d_ff, d)?,
            ffn_down: mat(g, src, ops, &p("ffn_down.weight"), &[d_ff as u64, d64], d, d_ff)?,
        });
    }

    Ok(Qwen3Asr {
        sample_rate,
        n_fft,
        hop_length,
        n_mels,
        mel_filters,
        mel_tables: Tables::new(),
        enc_d,
        enc_heads,
        enc_dk,
        enc_d_ff,
        ds_hidden,
        n_window,
        n_window_infer,
        max_source_pos,
        enc_eps,
        conv1_w,
        conv1_b,
        conv2_w,
        conv2_b,
        conv3_w,
        conv3_b,
        conv_out_w,
        enc_layers,
        ln_post_w,
        ln_post_b,
        proj1_w,
        proj1_b,
        proj2_w,
        proj2_b,
        d,
        d_ff,
        heads,
        kv_heads,
        dk,
        dec_eps,
        rope_theta,
        vocab_n,
        embed_rows,
        lm_head,
        dec_layers,
        dec_norm,
        prefix_ids,
        suffix_ids,
        eos_ids,
        asr_text_id,
        vocab,
    })
}

impl Qwen3Asr {
    pub fn compute_mel(&self, pcm: &[f32], par: &dyn Parallel) -> Mel {
        let n_bins = self.n_fft / 2 + 1;
        whisper_mel::log_mel_unpadded(pcm, &self.mel_filters, self.n_mels, n_bins, &self.mel_tables, par)
    }

    pub fn max_new_tokens(&self, t_enc: usize) -> usize {
        (t_enc * 4).clamp(128, 1024)
    }

    pub fn staging_bytes(&self) -> usize {
        let chunk_w = 2 * self.n_window;
        let t3_max = chunk_after_cnn_len(chunk_w);
        let win_max = t3_max * (self.n_window_infer / chunk_w).max(1);
        let max_elems = (PREFILL_CHUNK * self.d)
            .max(win_max * self.enc_d)
            .max(win_max * self.d)
            .max(chunk_w * self.n_mels);
        max_elems * 4
    }

    pub fn plan(&self, ops: &mut dyn Ops, cap_mel: usize) -> Result<Plan, EngineError> {
        let chunk_w = 2 * self.n_window;
        let t1_max = s2_len(chunk_w);
        let t2_max = s2_len(t1_max);
        let t3_max = s2_len(t2_max);
        let f1 = s2_len(self.n_mels);
        let f2 = s2_len(f1);
        let f3 = s2_len(f2);
        let c = self.ds_hidden;
        let u2_w = (9 * c).div_ceil(8) * 8;
        let win_max = t3_max * (self.n_window_infer / chunk_w).max(1);

        let cap_t = after_cnn_len(cap_mel, chunk_w).max(1);
        let cap_seq = self.prefix_ids.len() + cap_t + self.suffix_ids.len() + self.max_new_tokens(cap_t);
        let q_dim = self.heads * self.dk;
        let kv_dim = self.kv_heads * self.dk;

        let a = ops.arena_create();
        let res = (|| -> Result<Plan, EngineError> {
            let sin_pos = ops.buffer(a, t3_max * self.enc_d)?;
            let pos_data = sinusoid_pos_emb(t3_max, self.enc_d);
            ops.write(sin_pos, &pos_data)?;

            let dec_rope = ops.buffer(a, cap_seq * self.dk)?;
            let mut rt = Vec::new();
            rope_table(cap_seq, self.dk, self.rope_theta, &mut rt);
            ops.write(dec_rope, &rt)?;

            let mut k_cache = Vec::with_capacity(self.dec_layers.len());
            let mut v_cache = Vec::with_capacity(self.dec_layers.len());
            for _ in 0..self.dec_layers.len() {
                k_cache.push(ops.buffer(a, cap_seq * kv_dim)?);
                v_cache.push(ops.buffer(a, cap_seq * kv_dim)?);
            }

            Ok(Plan {
                arena: a,
                cap_mel,
                cap_seq,
                conv_in: ops.buffer(a, chunk_w * self.n_mels)?,
                u1: ops.buffer(a, t1_max * f1 * 16)?,
                c1: ops.buffer(a, t1_max * f1 * c)?,
                u2: ops.buffer(a, t2_max * f2 * u2_w)?,
                c2: ops.buffer(a, t2_max * f2 * c)?,
                u3: ops.buffer(a, t3_max * f3 * u2_w)?,
                c3: ops.buffer(a, t3_max * f3 * c)?,
                chunk_out: ops.buffer(a, t3_max * self.enc_d)?,
                sin_pos,
                blk_x: ops.buffer(a, win_max * self.enc_d)?,
                blk_h: ops.buffer(a, win_max * self.enc_d)?,
                blk_qkv: ops.buffer(a, win_max * 3 * self.enc_d)?,
                blk_att: ops.buffer(a, win_max * self.enc_d)?,
                blk_ff: ops.buffer(a, win_max * self.enc_d_ff)?,
                blk_proj: ops.buffer(a, win_max * self.d)?,
                k_cache,
                v_cache,
                dec_rope,
                dec_x: ops.buffer(a, PREFILL_CHUNK * self.d)?,
                dec_h: ops.buffer(a, PREFILL_CHUNK * self.d)?,
                dec_q: ops.buffer(a, PREFILL_CHUNK * q_dim)?,
                dec_q_norm: ops.buffer(a, PREFILL_CHUNK * q_dim)?,
                dec_k_tmp: ops.buffer(a, PREFILL_CHUNK * kv_dim)?,
                dec_k_norm: ops.buffer(a, PREFILL_CHUNK * kv_dim)?,
                dec_att: ops.buffer(a, PREFILL_CHUNK * q_dim)?,
                dec_ff_big: ops.buffer(a, PREFILL_CHUNK * 2 * self.d_ff)?,
                dec_ff: ops.buffer(a, PREFILL_CHUNK * self.d_ff)?,
                logits: ops.buffer(a, self.vocab_n + 1)?,
            })
        })();
        if res.is_err() {
            ops.arena_free(a);
        }
        res
    }

    /// Encode `mel` into `[t_enc][d]` audio embeddings in decoder width.
    pub fn encode(&self, ops: &mut dyn Ops, plan: &Plan, mel: &Mel) -> Result<(usize, Vec<f32>), EngineError> {
        let t_mel = mel.n_len;
        let n_mels = self.n_mels;
        let chunk_w = 2 * self.n_window;
        let n_chunks = t_mel.div_ceil(chunk_w);
        let pad_t = if n_chunks > 1 { chunk_w } else { t_mel };
        let t1 = s2_len(pad_t);
        let t2 = s2_len(t1);
        let t3 = s2_len(t2);
        let f1 = s2_len(n_mels);
        let f2 = s2_len(f1);
        let c = self.ds_hidden;

        let t_enc = after_cnn_len(t_mel, chunk_w);
        let mut enc_frames = vec![0.0f32; t_enc * self.enc_d];
        let mut chunk_mel = vec![0.0f32; pad_t * n_mels];

        let mut enc_off = 0usize;
        for ci in 0..n_chunks {
            let start = ci * chunk_w;
            let len = (t_mel - start).min(chunk_w);
            let out_len = chunk_after_cnn_len(len);

            // Pack [pad_t][n_mels] time-major from mel.data [n_mels][t_mel], zero-padded on right.
            chunk_mel.fill(0.0);
            for t in 0..len {
                let src_t = start + t;
                for m in 0..n_mels {
                    chunk_mel[t * n_mels + m] = mel.data[m * t_mel + src_t];
                }
            }

            ops.upload(plan.conv_in, &chunk_mel)?;
            ops.unfold2d(plan.conv_in, plan.u1, pad_t, n_mels, 1, 2, 1, 1, 1, 1);
            ops.matmul(plan.u1, &self.conv1_w, Some(&self.conv1_b), plan.c1, t1 * f1, Act::Gelu, 0.0);
            ops.unfold2d(plan.c1, plan.u2, t1, f1, c, 2, 1, 1, 1, 1);
            ops.matmul(plan.u2, &self.conv2_w, Some(&self.conv2_b), plan.c2, t2 * f2, Act::Gelu, 0.0);
            ops.unfold2d(plan.c2, plan.u3, t2, f2, c, 2, 1, 1, 1, 1);
            ops.matmul(plan.u3, &self.conv3_w, Some(&self.conv3_b), plan.c3, t3 * s2_len(f2), Act::Gelu, 0.0);
            ops.matmul(plan.c3, &self.conv_out_w, None, plan.chunk_out, t3, Act::None, 0.0);
            ops.add(plan.sin_pos, plan.chunk_out, out_len * self.enc_d);

            ops.read(plan.chunk_out, &mut enc_frames[enc_off * self.enc_d..(enc_off + out_len) * self.enc_d])?;
            enc_off += out_len;
        }

        // Windowed Transformer encoder + projector
        let win_aftercnn = t3 * (self.n_window_infer / chunk_w).max(1);
        let mut audio_emb = vec![0.0f32; t_enc * self.d];
        let mut blk_start = 0usize;
        while blk_start < t_enc {
            let blk_len = (t_enc - blk_start).min(win_aftercnn);
            ops.upload(plan.blk_x, &enc_frames[blk_start * self.enc_d..(blk_start + blk_len) * self.enc_d])?;

            for l in &self.enc_layers {
                ops.layer_norm(plan.blk_x, plan.blk_h, blk_len, self.enc_d, &l.attn_ln_w, &l.attn_ln_b, self.enc_eps);
                ops.matmul(plan.blk_h, &l.attn_qkv, Some(&l.attn_qkv_b), plan.blk_qkv, blk_len, Act::None, 0.0);
                ops.attention(plan.blk_qkv, plan.blk_att, blk_len, self.enc_heads, self.enc_dk, None);
                ops.matmul(plan.blk_att, &l.attn_out, Some(&l.attn_out_b), plan.blk_x, blk_len, Act::None, 1.0);

                ops.layer_norm(plan.blk_x, plan.blk_h, blk_len, self.enc_d, &l.ffn_ln_w, &l.ffn_ln_b, self.enc_eps);
                ops.matmul(plan.blk_h, &l.ffn_fc1, Some(&l.ffn_fc1_b), plan.blk_ff, blk_len, Act::Gelu, 0.0);
                ops.matmul(plan.blk_ff, &l.ffn_fc2, Some(&l.ffn_fc2_b), plan.blk_x, blk_len, Act::None, 1.0);
            }

            ops.layer_norm(plan.blk_x, plan.blk_h, blk_len, self.enc_d, &self.ln_post_w, &self.ln_post_b, self.enc_eps);
            ops.matmul(plan.blk_h, &self.proj1_w, Some(&self.proj1_b), plan.blk_x, blk_len, Act::Gelu, 0.0);
            ops.matmul(plan.blk_x, &self.proj2_w, Some(&self.proj2_b), plan.blk_proj, blk_len, Act::None, 0.0);

            ops.read(plan.blk_proj, &mut audio_emb[blk_start * self.d..(blk_start + blk_len) * self.d])?;
            blk_start += blk_len;
        }

        Ok((t_enc, audio_emb))
    }

    fn embed(&self, tokens: &[usize], out: &mut [f32]) {
        let d = self.d;
        for (r, &tok) in tokens.iter().enumerate() {
            self.embed_rows.row(tok.min(self.vocab_n - 1), &mut out[r * d..(r + 1) * d]);
        }
    }

    fn queue_decoder(&self, ops: &mut dyn Ops, plan: &Plan, rows: usize, p0: usize, emit_logits: bool) {
        let d = self.d;
        let heads = self.heads;
        let kv_heads = self.kv_heads;
        let dk = self.dk;
        let q_dim = heads * dk;
        let kv_dim = kv_heads * dk;
        let eps = self.dec_eps;
        let rope = plan.dec_rope.view(p0 * dk);

        for (li, l) in self.dec_layers.iter().enumerate() {
            ops.rms_norm(plan.dec_x, plan.dec_h, rows, d, &l.attn_norm, eps);
            ops.matmul(plan.dec_h, &l.q, None, plan.dec_q, rows, Act::None, 0.0);
            ops.matmul(plan.dec_h, &l.k, None, plan.dec_k_tmp, rows, Act::None, 0.0);
            ops.matmul(plan.dec_h, &l.v, None, plan.v_cache[li].view(p0 * kv_dim), rows, Act::None, 0.0);

            ops.rms_norm(plan.dec_q, plan.dec_q_norm, rows * heads, dk, &l.q_norm, eps);
            ops.rope(plan.dec_q_norm, plan.dec_q, rows, heads, dk, rope);
            ops.rms_norm(plan.dec_k_tmp, plan.dec_k_norm, rows * kv_heads, dk, &l.k_norm, eps);
            ops.rope(plan.dec_k_norm, plan.k_cache[li].view(p0 * kv_dim), rows, kv_heads, dk, rope);

            ops.gqa(plan.dec_q, q_dim, plan.k_cache[li], plan.v_cache[li], kv_dim, plan.dec_att, rows, p0 + rows, heads, kv_heads, dk, Some(p0));
            ops.matmul(plan.dec_att, &l.o, None, plan.dec_x, rows, Act::None, 1.0);

            ops.rms_norm(plan.dec_x, plan.dec_h, rows, d, &l.ffn_norm, eps);
            ops.matmul(plan.dec_h, &l.ffn_gate_up, None, plan.dec_ff_big, rows, Act::None, 0.0);
            ops.swiglu(plan.dec_ff_big, plan.dec_ff, rows, self.d_ff);
            ops.matmul(plan.dec_ff, &l.ffn_down, None, plan.dec_x, rows, Act::None, 1.0);
        }

        if emit_logits {
            let last = plan.dec_x.view((rows - 1) * d);
            ops.rms_norm(last, plan.dec_h, 1, d, &self.dec_norm, eps);
            ops.matmul(plan.dec_h, &self.lm_head, None, plan.logits, 1, Act::None, 0.0);
        }
    }

    /// Run KV-cached greedy decoding given `[t_enc][d]` audio embeddings.
    pub fn decode(&self, ops: &mut dyn Ops, plan: &Plan, t_enc: usize, audio_emb: &[f32]) -> Result<Vec<usize>, EngineError> {
        let d = self.d;
        let p_pre = self.prefix_ids.len();
        let p_suf = self.suffix_ids.len();
        let total_prefill = p_pre + t_enc + p_suf;
        let max_new = self.max_new_tokens(t_enc);
        if total_prefill + max_new > plan.cap_seq {
            return Err(EngineError::Failed(String::from("sequence exceeds qwen3_asr decoder plan")));
        }

        // Assemble [prefix_emb; audio_emb; suffix_emb]
        let mut prefill = vec![0.0f32; total_prefill * d];
        self.embed(&self.prefix_ids, &mut prefill[..p_pre * d]);
        prefill[p_pre * d..(p_pre + t_enc) * d].copy_from_slice(&audio_emb[..t_enc * d]);
        self.embed(&self.suffix_ids, &mut prefill[(p_pre + t_enc) * d..]);

        // Chunked prefill
        let mut pos = 0usize;
        while pos < total_prefill {
            let rows = (total_prefill - pos).min(PREFILL_CHUNK);
            let is_last = pos + rows == total_prefill;
            ops.upload(plan.dec_x, &prefill[pos * d..(pos + rows) * d])?;
            self.queue_decoder(ops, plan, rows, pos, is_last);
            pos += rows;
        }

        // Autoregressive greedy loop
        let mut out = Vec::new();
        let mut tok_emb = vec![0.0f32; d];
        loop {
            let tok = ops.argmax(plan.logits, self.vocab_n)?;
            if self.eos_ids.contains(&tok) {
                break;
            }
            out.push(tok);
            if out.len() >= max_new || pos >= plan.cap_seq {
                break;
            }
            self.embed(&[tok], &mut tok_emb);
            ops.upload(plan.dec_x, &tok_emb)?;
            self.queue_decoder(ops, plan, 1, pos, true);
            pos += 1;
        }

        Ok(out)
    }

    /// Extract the transcript text from raw generated token IDs (stripping the
    /// `language <Lang><asr_text>` prefix and special tokens, and decoding
    /// GPT-2 byte-level BPE).
    pub fn detokenize(&self, tokens: &[usize]) -> String {
        detokenize(&self.vocab, tokens, self.asr_text_id)
    }
}

fn gpt2_unicode_to_byte() -> [Option<u8>; 324] {
    let mut table = [None; 324];
    let mut used = [false; 256];
    for b in (33u8..=126).chain(161..=172).chain(174..=255) {
        table[b as usize] = Some(b);
        used[b as usize] = true;
    }
    let mut n = 0usize;
    for b in 0..=255u8 {
        if !used[b as usize] {
            table[256 + n] = Some(b);
            n += 1;
        }
    }
    table
}

/// Decode Qwen2/Qwen3 byte-level BPE tokens, taking only tokens after
/// `asr_text_id` when present and skipping special tokens.
pub fn detokenize(vocab: &[String], tokens: &[usize], asr_text_id: usize) -> String {
    let slice = match tokens.iter().position(|&t| t == asr_text_id) {
        Some(idx) => &tokens[idx + 1..],
        None => tokens,
    };
    let inv = gpt2_unicode_to_byte();
    let mut bytes = Vec::with_capacity(slice.len() * 4);
    let mut utf8_buf = [0u8; 4];
    for &tok in slice {
        let Some(piece) = vocab.get(tok) else { continue };
        if piece.is_empty() || (piece.starts_with("<|") && piece.ends_with("|>")) || piece == "<asr_text>" {
            continue;
        }
        for ch in piece.chars() {
            let cp = ch as usize;
            if cp < inv.len() {
                if let Some(b) = inv[cp] {
                    bytes.push(b);
                    continue;
                }
            }
            bytes.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
        }
    }
    String::from_utf8_lossy(&bytes).trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn after_cnn_len_matches_qwen3_formula() {
        // Matches Qwen3-ASR's `_get_feat_extract_output_lengths`
        assert_eq!(after_cnn_len(0, 100), 0);
        assert_eq!(after_cnn_len(1, 100), 1);
        assert_eq!(after_cnn_len(50, 100), 7);
        assert_eq!(after_cnn_len(99, 100), 13);
        assert_eq!(after_cnn_len(100, 100), 13);
        assert_eq!(after_cnn_len(101, 100), 14);
        assert_eq!(after_cnn_len(150, 100), 20);
        assert_eq!(after_cnn_len(300, 100), 39);
        assert_eq!(after_cnn_len(800, 100), 104);
        assert_eq!(after_cnn_len(3000, 100), 390);
    }

    #[test]
    fn sinusoid_pos_emb_pos0() {
        let pe = sinusoid_pos_emb(4, 8);
        assert_eq!(pe.len(), 32);
        for i in 0..4 {
            assert!(pe[i].abs() < 1e-6);
            assert!((pe[4 + i] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn detokenize_strips_language_header_and_decodes_bpe() {
        let vocab = vec![
            String::from("language"),
            String::from("\u{0120}English"),
            String::from("<asr_text>"),
            String::from("Hello"),
            String::from(","),
            String::from("\u{0120}world"),
            String::from("!"),
            String::from("<|im_end|>"),
        ];
        assert_eq!(detokenize(&vocab, &[0, 1, 2, 3, 4, 5, 6, 7], 2), "Hello, world!");
        assert_eq!(detokenize(&vocab, &[3, 4, 5, 6], 2), "Hello, world!");
    }

    #[test]
    fn real_model_transcribe_if_env_set() {
        let Ok(gguf_path) = std::env::var("VOXASR_TEST_QWEN3_ASR_GGUF") else {
            return;
        };
        let Ok(wav_path) = std::env::var("VOXASR_TEST_WAV") else {
            return;
        };
        let src = crate::gguf::FileSource::open(&gguf_path).expect("open gguf");
        let g = crate::gguf::read_header(&src).expect("read gguf header");
        let par: std::sync::Arc<dyn Parallel> = std::sync::Arc::new(crate::par::Serial);
        let mut loader = crate::cpu::CpuLoader::new(par.clone());
        let model = load(&g, &src, &mut loader).expect("load qwen3_asr");
        let weights = loader.finish();
        let mut ops = crate::cpu::CpuOps::new(weights, &crate::kernels::PORTABLE, par.clone());
        let bytes = std::fs::read(&wav_path).expect("read wav");
        let pcm = crate::wav::parse(&bytes).expect("parse wav");
        let mel = model.compute_mel(&pcm, par.as_ref());
        let plan = model.plan(&mut ops, mel.n_len).expect("plan");
        let (t_enc, audio_emb) = model.encode(&mut ops, &plan, &mel).expect("encode");
        let tokens = model.decode(&mut ops, &plan, t_enc, &audio_emb).expect("decode");
        let text = model.detokenize(&tokens);
        assert!(!text.is_empty(), "expected non-empty transcript");
    }
}
