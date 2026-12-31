//! Moonshine Streaming (`general.architecture = moonshine_streaming`):
//! raw 16 kHz waveform -> per-frame CMVN + asinh compression + Linear+SiLU +
//! 2x causal stride-2 Conv1d (50 Hz) -> position-free ("ergodic") sliding-window
//! Transformer encoder -> absolute-position Adapter (+ optional projection) ->
//! causal partial-RoPE Transformer decoder with KV cache, cross-attention, and
//! untied `lm_head` -> greedy autoregressive decoding.
//!
//! Supports both one-shot offline transcription (using bounded exact encoder
//! windows for long clips) and true stateful incremental streaming: because the
//! conv stack is causal and the encoder is position-free with bounded sliding
//! windows `(left_i, right_i)`, retaining 4-frame conv histories and per-layer
//! sliding-window KV/lookahead buffers on-device encodes every incoming frame
//! exactly once and produces the exact same cross-attention K/V cache as
//! one-shot encoding.
//!
//! ```text
//! Frontend (host CMVN + asinh, device linear + causal conv1/conv2):
//!   frames = reshape(right_pad(pcm, frame_len), [T_frames, frame_len])
//!   x = asinh(exp(log_k) * CMVN(frames, eps=cmvn_eps))
//!   x = SiLU(Linear(x))                                     [T_frames][enc_d]
//!   x = SiLU(CausalConv1d(x, k=5, s=2, left_pad=4) + b1)    [T1][2*enc_d]
//!   x = CausalConv1d(x, k=5, s=2, left_pad=4) + b2          [T_enc][enc_d]
//!
//! Encoder (enc_n_layers, pre-LN without bias, pre-folded unit-offset weights):
//!   x += SlidingWindowAttn(LN(x), left_i, right_i)          (no RoPE; enc_attn_d <= enc_d)
//!   x += fc2(GELU(fc1(LN(x))))
//!   enc = LN_final(x)
//!
//! Adapter:
//!   y = enc + pos_emb[abs_frame]                            [T_enc][enc_d]
//!   adapted = proj(y)  (if adapter_has_proj)                [T_enc][dec_d]
//!
//! Decoder (dec_n_layers, pre-LN without bias, eps=1e-5, untied lm_head):
//!   x = E[token]
//!   x += SelfAttn_RoPE(LN(x))                               (causal, partial interleaved RoPE)
//!   x += CrossAttn(LN(x), adapted)                          (K/V precomputed per frame)
//!   x += fc2(SwiGLU(fc1(LN(x))))                            (fc1 halves swapped to [gate; value])
//!   logits = LN_final(x) . lm_head^T
//! ```

use crate::cohere::HostRows;
use crate::gguf::{self, Gguf, TensorSource, TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};
use crate::kernels::f32_to_f16;
use crate::load::{dtype_of, host, key_usize, mat, mat_from, vecw};
use crate::moonshine::{build_rope_table, detokenize as moonshine_detokenize};
use crate::ops::{Act, ArenaId, Buf, DType, EngineError, Ops, Weight, WeightSink};
use crate::par::{rows_mut, Parallel};

/// LayerNorm epsilon used across Moonshine Streaming encoder and decoder blocks.
const LN_EPS: f32 = 1e-5;

/// Frontend causal conv-stack left-pad slack in encoder output frames.
/// Two k=5, s=2 causal convolutions need 4 + 2*(4 + 2) = 16 embedder frames
/// (= 4 encoder frames at 4x subsampling) of real left history so streaming
/// slices match one-shot encoding at chunk boundaries.
pub const FRONTEND_PAD_ENC_FRAMES: usize = 4;

/// Default encoder emit window size for bounded-memory offline encoding.
pub const OFFLINE_ENCODE_WINDOW_EMIT: usize = 768;

/// Default encoder chunk size (in encoder output frames) for the stateful
/// per-layer streaming encoder (`64` frames = 1.28 s max per sub-step).
pub const STREAM_ENCODE_CHUNK: usize = 64;

pub struct EncLayer {
    pub norm_attn: Weight,
    /// Stacked [q; k; v] projection: `[3 * enc_attn_d][enc_d_pad]`.
    pub qkv: Weight,
    /// Output projection: `[enc_d][enc_attn_d]`.
    pub out: Weight,
    pub norm_ffn: Weight,
    /// `[enc_ffn_d][enc_d_pad]`.
    pub fc1: Weight,
    pub fc1_b: Weight,
    /// `[enc_d][enc_ffn_d]`.
    pub fc2: Weight,
    pub fc2_b: Weight,
    pub left_window: usize,
    pub right_window: usize,
}

pub struct DecLayer {
    pub norm_self: Weight,
    pub self_q: Weight,
    /// Self-attention keys and values stacked: `[2 * dec_d][dec_d]`.
    pub self_kv: Weight,
    pub self_out: Weight,
    pub norm_cross: Weight,
    pub cross_q: Weight,
    /// Cross-attention keys and values stacked: `[2 * dec_d][dec_d]`.
    pub cross_kv: Weight,
    pub cross_out: Weight,
    pub norm_ffn: Weight,
    /// Pre-swapped `[gate; value]` projection: `[2 * dec_ffn_d][dec_d]`.
    pub ff_up: Weight,
    pub ff_up_b: Weight,
    pub ff_down: Weight,
    pub ff_down_b: Weight,
}

pub struct MoonshineStreaming {
    pub sample_rate: usize,
    pub enc_d: usize,
    /// `enc_d` rounded up to a multiple of 8 (required by Vulkan GEMM `K % 8 == 0`).
    pub enc_d_pad: usize,
    pub enc_heads: usize,
    pub enc_dk: usize,
    pub enc_attn_d: usize,
    pub enc_ffn_d: usize,
    pub frame_len: usize,
    pub frame_len_pad: usize,
    pub conv2_c_in_pad: usize,
    pub cmvn_eps: f32,
    pub comp_k: f32,

    pub dec_d: usize,
    pub dec_heads: usize,
    pub dec_dk: usize,
    pub dec_ffn_d: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub max_pos: usize,
    pub vocab_n: usize,
    pub bos: usize,
    pub eos: usize,

    pub zero_enc: Weight,
    pub zero_dec: Weight,
    pub embed_linear_w: Weight,
    pub conv1_w: Weight,
    pub conv1_b: Weight,
    pub conv2_w: Weight,
    pub conv2_b: Weight,
    pub enc_layers: Vec<EncLayer>,
    pub enc_final_norm: Weight,

    pub adapter_pos_emb: HostRows,
    pub adapter_proj: Option<Weight>,

    pub dec_embed_rows: HostRows,
    pub dec_lm_head: Weight,
    pub dec_layers: Vec<DecLayer>,
    pub dec_final_norm: Weight,
    pub vocab: Vec<String>,
}

/// Activation buffers for one Moonshine Streaming session or stream, all in one arena.
pub struct Plan {
    pub arena: ArenaId,
    /// Max encoder output frames processed in a single encoder window pass.
    pub cap_enc_win: usize,
    /// Max accumulated encoder frames held in the decoder's cross-attention KV cache.
    pub cap_cross: usize,
    /// Max decoder autoregressive steps held in the self-attention KV cache.
    pub cap_dec: usize,

    pub frames: Buf,
    pub lin: Buf,
    pub lin_pad: Option<Buf>,
    /// Shared scratch for `unfold1d` (conv1 & conv2) and encoder FFN hidden.
    pub enc_scratch: Buf,
    pub c1: Buf,
    pub c1_pad: Option<Buf>,
    pub enc_x: Buf,
    pub enc_h: Buf,
    pub enc_h_pad: Option<Buf>,
    pub enc_qkv: Buf,
    pub enc_att: Buf,
    pub enc_out: Buf,
    pub pos_buf: Buf,
    pub adapted: Option<Buf>,

    pub cross: Vec<Buf>,
    pub selfkv: Vec<Buf>,
    pub dec_rope: Buf,
    pub dec_x: Buf,
    pub dec_h: Buf,
    pub dec_q: Buf,
    pub dec_att: Buf,
    pub dec_ff2: Buf,
    pub dec_ff: Buf,
    pub logits: Buf,
}

/// Per-layer stateful streaming encoder state (device buffers + valid lengths).
pub struct StreamLayerState {
    /// Cached `[q, k, v]` rows for the last `kv_len <= (left - 1) + (right - 1)` frames.
    pub kv_buf: Buf,
    /// Number of valid rows currently in `kv_buf`.
    pub kv_len: usize,
    /// Buffered residual input `x` waiting for future lookahead (`right > 1` layers only).
    pub pend_x: Option<Buf>,
    /// Number of buffered lookahead frames currently in `pend_x` (`<= right - 1`).
    pub pending_len: usize,
}

/// Activation and state buffers for a true stateful incremental streaming
/// Moonshine Streaming session (CPU or Vulkan), all in one arena.
///
/// Retains `conv1` (4 frames), `conv2` (4 frames), and per-layer sliding-window
/// KV/lookahead state across `feed()` calls so each incoming chunk is encoded
/// exactly once (zero redundant re-encoding of prior audio).
pub struct StreamPlan {
    pub arena: ArenaId,
    /// Max new conv2 frames processed per encoder step.
    pub cap_chunk: usize,
    /// Max frames exiting a layer in one step (`cap_chunk + R_total`).
    pub cap_out: usize,
    /// Max accumulated encoder frames in the decoder cross-attention KV cache.
    pub cap_cross: usize,
    /// Max decoder autoregressive steps in the self-attention KV cache.
    pub cap_dec: usize,

    // Persistent conv left-context histories (4 frames each, zeroed on reset).
    pub conv1_hist: Buf,
    pub conv2_hist: Buf,
    // Per-layer sliding-window KV & lookahead state.
    pub layers: Vec<StreamLayerState>,

    // Per-step encoder workspace.
    pub frames: Buf,
    pub lin: Buf,
    pub lin_conv1_in: Buf,
    pub enc_scratch: Buf,
    pub c1: Buf,
    pub c1_conv2_in: Buf,
    pub work_x: Buf,
    pub layer_x: Buf,
    pub enc_h: Buf,
    pub enc_h_pad: Option<Buf>,
    pub layer_qkv: Buf,
    pub layer_att: Buf,
    pub enc_out: Buf,
    pub pos_buf: Buf,
    pub adapted: Option<Buf>,

    // Persistent decoder cross-KV and per-decode self-KV caches.
    pub cross: Vec<Buf>,
    pub selfkv: Vec<Buf>,
    pub dec_rope: Buf,
    pub dec_x: Buf,
    pub dec_h: Buf,
    pub dec_q: Buf,
    pub dec_att: Buf,
    pub dec_ff2: Buf,
    pub dec_ff: Buf,
    pub logits: Buf,
}

/// Output frames of one causal stride-2 Conv1d (`left_pad = k - 1`, `right_pad = 0`).
#[inline]
pub fn causal_s2_out(t_in: usize) -> usize {
    if t_in == 0 {
        0
    } else {
        (t_in + 1) / 2
    }
}

/// Number of encoder output frames for `n_samples` raw PCM samples (after
/// right-padding to a multiple of `frame_len`).
pub fn encoder_t_enc(n_samples: usize, frame_len: usize) -> usize {
    if n_samples == 0 || frame_len == 0 {
        return 0;
    }
    let t_frames = n_samples.div_ceil(frame_len);
    let t1 = causal_s2_out(t_frames);
    causal_s2_out(t1)
}

/// Decode Moonshine Streaming BPE token IDs to UTF-8 text.
pub fn detokenize(vocab: &[String], tokens: &[usize]) -> String {
    moonshine_detokenize(vocab, tokens)
}

/// Length of the longest common prefix of two token-ID slices.
pub fn longest_common_prefix(a: &[usize], b: &[usize]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

// ---------------------------------------------------------------------------
// Repetition guard (protects greedy AR decoding on silent/degenerate audio)
// ---------------------------------------------------------------------------

struct RepeatBar {
    max_block: usize,
    copies: usize,
    min_tokens: usize,
    max_tokens: usize,
    min_copies: usize,
}

const STOP_BAR: RepeatBar = RepeatBar {
    max_block: 128,
    copies: 8,
    min_tokens: 64,
    max_tokens: 192,
    min_copies: 4,
};

const BUDGET_TRIM_BAR: RepeatBar = RepeatBar {
    max_block: 256,
    copies: 3,
    min_tokens: 32,
    max_tokens: 256 * 3,
    min_copies: 3,
};

fn repeat_copies_needed(bar: &RepeatBar, block: usize) -> usize {
    let span = (bar.copies * block).max(bar.min_tokens).min(bar.max_tokens);
    bar.min_copies.max(span.div_ceil(block))
}

fn repeating_tail_block(ids: &[usize], bar: &RepeatBar) -> usize {
    let n = ids.len();
    for block in 1..=bar.max_block {
        let copies = repeat_copies_needed(bar, block);
        let span = block * copies;
        if span > n {
            continue;
        }
        let mut periodic = true;
        let mut i = n - 1;
        let stop = n - span + block;
        while i >= stop {
            if ids[i] != ids[i - block] {
                periodic = false;
                break;
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
        if periodic {
            return block;
        }
    }
    0
}

fn trim_repeating_tail(ids: &mut Vec<usize>, block: usize) {
    while block > 0 && ids.len() >= 2 * block {
        let n = ids.len();
        if ids[n - block..n] == ids[n - 2 * block..n - block] {
            ids.truncate(n - block);
        } else {
            break;
        }
    }
}

/// If `ids` ends in a strong repeating loop, trim redundant copies and return `true`.
pub fn stop_on_repetition(ids: &mut Vec<usize>) -> bool {
    let block = repeating_tail_block(ids, &STOP_BAR);
    if block == 0 {
        return false;
    }
    trim_repeating_tail(ids, block);
    true
}

/// At a budget stop before EOS, trim any trailing repeating block at a lower threshold.
pub fn trim_repetition_at_budget_stop(ids: &mut Vec<usize>) {
    let block = repeating_tail_block(ids, &BUDGET_TRIM_BAR);
    if block > 0 {
        trim_repeating_tail(ids, block);
    }
}

// ---------------------------------------------------------------------------
// Weight loading helpers (zero-copy / panel-cache aware)
// ---------------------------------------------------------------------------

fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
    }
    out
}

/// Load a `[rows][cols]` matrix, zero-padding each row to `cols_pad` (`cols_pad % 8 == 0`)
/// when `cols < cols_pad`.
fn load_padded_mat(
    g: &Gguf,
    src: &dyn TensorSource,
    ops: &mut dyn WeightSink,
    name: &str,
    rows: usize,
    cols: usize,
    cols_pad: usize,
) -> Result<Weight, String> {
    if cols == cols_pad {
        return mat(g, src, ops, name, &[cols as u64, rows as u64], rows, cols);
    }
    let idx = g.expect(name, &[cols as u64, rows as u64])?;
    let ty = g.tensors[idx].dtype;
    let out_dt = if ty == TYPE_F32 { DType::F32 } else { DType::F16 };
    if let Some(w) = ops.take_cached(rows, cols_pad, out_dt) {
        return Ok(w);
    }
    if ty == TYPE_F16 {
        let raw = g.tensor_vec(src, idx)?;
        let mut padded = vec![0u8; rows * cols_pad * 2];
        let src_row = cols * 2;
        let dst_row = cols_pad * 2;
        for r in 0..rows {
            padded[r * dst_row..r * dst_row + src_row].copy_from_slice(&raw[r * src_row..(r + 1) * src_row]);
        }
        return ops.weight_f16(&[&padded], rows, cols_pad).map_err(|e| format!("{}: {}", name, e));
    }
    let vals = gguf::to_f32(g, src, idx)?;
    let mut padded = vec![0.0f32; rows * cols_pad];
    for r in 0..rows {
        padded[r * cols_pad..r * cols_pad + cols].copy_from_slice(&vals[r * cols..(r + 1) * cols]);
    }
    if out_dt == DType::F32 {
        ops.weight_f32(&padded, rows, cols_pad).map_err(|e| format!("{}: {}", name, e))
    } else {
        let bytes = f32_to_f16_bytes(&padded);
        ops.weight_f16(&[&bytes], rows, cols_pad).map_err(|e| format!("{}: {}", name, e))
    }
}

/// Load `[q; k; v]` stacked into `[3 * rows_each][cols_pad]`.
fn load_stacked_padded_qkv(
    g: &Gguf,
    src: &dyn TensorSource,
    ops: &mut dyn WeightSink,
    q_name: &str,
    k_name: &str,
    v_name: &str,
    rows_each: usize,
    cols: usize,
    cols_pad: usize,
) -> Result<Weight, String> {
    let qi = g.expect(q_name, &[cols as u64, rows_each as u64])?;
    let ki = g.expect(k_name, &[cols as u64, rows_each as u64])?;
    let vi = g.expect(v_name, &[cols as u64, rows_each as u64])?;
    if cols == cols_pad {
        return mat_from(g, src, ops, q_name, &[qi, ki, vi], 3 * rows_each, cols);
    }
    let idxs = [qi, ki, vi];
    let all_f32 = idxs.iter().all(|&i| g.tensors[i].dtype == TYPE_F32);
    let out_dt = if all_f32 { DType::F32 } else { DType::F16 };
    let total_rows = 3 * rows_each;
    if let Some(w) = ops.take_cached(total_rows, cols_pad, out_dt) {
        return Ok(w);
    }
    if idxs.iter().all(|&i| g.tensors[i].dtype == TYPE_F16) {
        let mut padded = vec![0u8; total_rows * cols_pad * 2];
        let src_row = cols * 2;
        let dst_row = cols_pad * 2;
        for (part, &idx) in idxs.iter().enumerate() {
            let raw = g.tensor_vec(src, idx)?;
            let row_off = part * rows_each;
            for r in 0..rows_each {
                let dst = (row_off + r) * dst_row;
                padded[dst..dst + src_row].copy_from_slice(&raw[r * src_row..(r + 1) * src_row]);
            }
        }
        return ops.weight_f16(&[&padded], total_rows, cols_pad).map_err(|e| format!("{}: {}", q_name, e));
    }
    let mut padded = vec![0.0f32; total_rows * cols_pad];
    for (part, &idx) in idxs.iter().enumerate() {
        let vals = gguf::to_f32(g, src, idx)?;
        let row_off = part * rows_each;
        for r in 0..rows_each {
            let dst = (row_off + r) * cols_pad;
            padded[dst..dst + cols].copy_from_slice(&vals[r * cols..(r + 1) * cols]);
        }
    }
    if out_dt == DType::F32 {
        ops.weight_f32(&padded, total_rows, cols_pad).map_err(|e| format!("{}: {}", q_name, e))
    } else {
        let bytes = f32_to_f16_bytes(&padded);
        ops.weight_f16(&[&bytes], total_rows, cols_pad).map_err(|e| format!("{}: {}", q_name, e))
    }
}

/// Load a PyTorch/GGUF 1-D conv kernel `[k=5, c_in, c_out]` (row-major `[c_out][c_in][5]`)
/// reordered to `unfold1d` layout `[c_out][5 * c_in_pad]` (`tap * c_in_pad + ci`, zero-padded).
fn load_conv1d_k5(
    g: &Gguf,
    src: &dyn TensorSource,
    ops: &mut dyn WeightSink,
    name: &str,
    c_out: usize,
    c_in: usize,
    c_in_pad: usize,
) -> Result<Weight, String> {
    let idx = g.expect(name, &[5, c_in as u64, c_out as u64])?;
    let ty = g.tensors[idx].dtype;
    let out_dt = if ty == TYPE_F32 { DType::F32 } else { DType::F16 };
    let cols = 5 * c_in_pad;
    if let Some(w) = ops.take_cached(c_out, cols, out_dt) {
        return Ok(w);
    }
    if ty == TYPE_F16 {
        let raw = g.tensor_vec(src, idx)?;
        let mut dst = vec![0u8; c_out * cols * 2];
        for co in 0..c_out {
            let dbase = co * cols;
            let sbase = co * c_in * 5;
            for ci in 0..c_in {
                for q in 0..5 {
                    let si = (sbase + ci * 5 + q) * 2;
                    let di = (dbase + q * c_in_pad + ci) * 2;
                    dst[di] = raw[si];
                    dst[di + 1] = raw[si + 1];
                }
            }
        }
        return ops.weight_f16(&[&dst], c_out, cols).map_err(|e| format!("{}: {}", name, e));
    }
    let vals = gguf::to_f32(g, src, idx)?;
    let mut dst = vec![0.0f32; c_out * cols];
    for co in 0..c_out {
        let dbase = co * cols;
        let sbase = co * c_in * 5;
        for ci in 0..c_in {
            for q in 0..5 {
                dst[dbase + q * c_in_pad + ci] = vals[sbase + ci * 5 + q];
            }
        }
    }
    if out_dt == DType::F32 {
        ops.weight_f32(&dst, c_out, cols).map_err(|e| format!("{}: {}", name, e))
    } else {
        let bytes = f32_to_f16_bytes(&dst);
        ops.weight_f16(&[&bytes], c_out, cols).map_err(|e| format!("{}: {}", name, e))
    }
}

fn stacked_kv(
    g: &Gguf,
    src: &dyn TensorSource,
    ops: &mut dyn WeightSink,
    k_name: &str,
    v_name: &str,
    d: usize,
) -> Result<Weight, String> {
    let d64 = d as u64;
    let ki = g.expect(k_name, &[d64, d64])?;
    let vi = g.expect(v_name, &[d64, d64])?;
    mat_from(g, src, ops, k_name, &[ki, vi], 2 * d, d)
}

/// Load a `[2 * half_rows][cols]` matrix with its top and bottom row halves swapped,
/// converting `[value; gate]` (Moonshine HF / GGUF order) to `[gate; value]` (for `Ops::swiglu`).
fn load_swapped_halves_mat(
    g: &Gguf,
    src: &dyn TensorSource,
    ops: &mut dyn WeightSink,
    name: &str,
    half_rows: usize,
    cols: usize,
) -> Result<Weight, String> {
    let rows = 2 * half_rows;
    let idx = g.expect(name, &[cols as u64, rows as u64])?;
    let ty = g.tensors[idx].dtype;
    let dt = dtype_of(ty);
    let kquant = ty == TYPE_Q4_K || ty == TYPE_Q5_K || ty == TYPE_Q6_K;
    let effective_dt = if ty == TYPE_F16 || (ty == TYPE_Q8_0 && cols % 32 == 0) || (kquant && cols % 256 == 0) {
        dt.unwrap()
    } else if ty == TYPE_BF16 && cols % 2 == 0 {
        DType::F16
    } else if gguf::is_q8_convertible(ty) && cols % 32 == 0 {
        DType::Q8_0
    } else if gguf::block_info(ty).is_some() {
        DType::F32
    } else {
        return Err(format!("{}: unsupported type {}", name, ty));
    };
    if let Some(w) = ops.take_cached(rows, cols, effective_dt) {
        return Ok(w);
    }
    if ty == TYPE_F16 || (ty == TYPE_Q8_0 && cols % 32 == 0) || (kquant && cols % 256 == 0) {
        let t = &g.tensors[idx];
        let half_bytes = t.nbytes / 2;
        if let Some(b) = src.bytes(t.start as u64, t.nbytes) {
            let parts = [&b[half_bytes..], &b[..half_bytes]];
            return match ty {
                TYPE_F16 => ops.weight_f16(&parts, rows, cols),
                TYPE_Q8_0 => ops.weight_q8_0(&parts, rows, cols),
                _ => ops.weight_kquant(&parts, rows, cols, effective_dt),
            }
            .map_err(|e| format!("{}: {}", name, e));
        }
        let owned = g.tensor_vec(src, idx)?;
        let parts = [&owned[half_bytes..], &owned[..half_bytes]];
        return match ty {
            TYPE_F16 => ops.weight_f16(&parts, rows, cols),
            TYPE_Q8_0 => ops.weight_q8_0(&parts, rows, cols),
            _ => ops.weight_kquant(&parts, rows, cols, effective_dt),
        }
        .map_err(|e| format!("{}: {}", name, e));
    }
    if ty == TYPE_BF16 && cols % 2 == 0 {
        let owned = g.tensor_vec(src, idx)?;
        let half_bytes = owned.len() / 2;
        let mut f16 = Vec::with_capacity(rows * cols * 2);
        gguf::convert_bf16_to_f16(&owned[half_bytes..], &mut f16);
        gguf::convert_bf16_to_f16(&owned[..half_bytes], &mut f16);
        return ops.weight_f16(&[&f16], rows, cols).map_err(|e| format!("{}: {}", name, e));
    }
    if gguf::is_q8_convertible(ty) && cols % 32 == 0 {
        let owned = g.tensor_vec(src, idx)?;
        let half_bytes = owned.len() / 2;
        let mut q8 = Vec::with_capacity(rows * (cols / 32) * 34);
        gguf::convert_to_q8_0(ty, &owned[half_bytes..], &mut q8)?;
        gguf::convert_to_q8_0(ty, &owned[..half_bytes], &mut q8)?;
        return ops.weight_q8_0(&[&q8], rows, cols).map_err(|e| format!("{}: {}", name, e));
    }
    let vals = gguf::to_f32(g, src, idx)?;
    let half = half_rows * cols;
    let mut swapped = Vec::with_capacity(vals.len());
    swapped.extend_from_slice(&vals[half..]);
    swapped.extend_from_slice(&vals[..half]);
    ops.weight_f32(&swapped, rows, cols).map_err(|e| format!("{}: {}", name, e))
}

fn load_swapped_halves_vec(
    g: &Gguf,
    src: &dyn TensorSource,
    ops: &mut dyn WeightSink,
    name: &str,
    half_len: usize,
) -> Result<Weight, String> {
    let n = 2 * half_len;
    g.expect(name, &[n as u64])?;
    if let Some(w) = ops.take_cached(1, n, DType::F32) {
        return Ok(w);
    }
    let vals = host(g, src, name, &[n as u64])?;
    let mut swapped = Vec::with_capacity(n);
    swapped.extend_from_slice(&vals[half_len..]);
    swapped.extend_from_slice(&vals[..half_len]);
    ops.weight_f32(&swapped, 1, n).map_err(|e| format!("{}: {}", name, e))
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<MoonshineStreaming, String> {
    if g.get_str("general.architecture")? != "moonshine_streaming" {
        return Err(String::from("not a moonshine_streaming model"));
    }

    let k = |s: &str| key_usize(g, &format!("stt.moonshine_streaming.{}", s));
    let sample_rate = key_usize(g, "stt.frontend.sample_rate")?;
    let enc_n_layers = k("encoder.n_layers")?;
    let enc_d = k("encoder.d_model")?;
    let enc_heads = k("encoder.n_heads")?;
    let enc_kv_heads = k("encoder.n_kv_heads").unwrap_or(enc_heads);
    let enc_dk = k("encoder.head_dim")?;
    let enc_ffn_d = k("encoder.ffn_dim")?;
    let frame_len = k("encoder.frame_len")?;
    let enc_act = g.get_str("stt.moonshine_streaming.encoder.activation").unwrap_or("gelu");
    if enc_act != "gelu" {
        return Err(format!("moonshine_streaming: unsupported encoder activation '{}'", enc_act));
    }
    if enc_heads == 0 || enc_dk == 0 || enc_kv_heads != enc_heads {
        return Err(String::from("moonshine_streaming: unsupported encoder head configuration"));
    }
    let enc_attn_d = enc_heads * enc_dk;
    if enc_d < enc_attn_d || frame_len == 0 {
        return Err(String::from("moonshine_streaming: bad encoder dimensions"));
    }

    let raw_windows = g.get_ints("stt.moonshine_streaming.encoder.sliding_windows")?;
    if raw_windows.len() != 2 * enc_n_layers {
        return Err(format!(
            "moonshine_streaming: sliding_windows length {} != 2 * {}",
            raw_windows.len(),
            enc_n_layers
        ));
    }
    let mut sliding_windows = Vec::with_capacity(enc_n_layers);
    for l in 0..enc_n_layers {
        let lw = raw_windows[2 * l];
        let rw = raw_windows[2 * l + 1];
        if lw < 1 || rw < 0 {
            return Err(format!("moonshine_streaming: invalid sliding window ({}, {}) at layer {}", lw, rw, l));
        }
        sliding_windows.push((lw as usize, rw as usize));
    }

    let dec_n_layers = k("decoder.n_layers")?;
    let dec_d = k("decoder.d_model")?;
    let dec_heads = k("decoder.n_heads")?;
    let dec_kv_heads = k("decoder.n_kv_heads").unwrap_or(dec_heads);
    let dec_dk = k("decoder.head_dim")?;
    let dec_ffn_d = k("decoder.ffn_dim")?;
    let max_pos = k("decoder.max_position_embeddings")?;
    let dec_act = g.get_str("stt.moonshine_streaming.decoder.activation").unwrap_or("silu");
    if dec_act != "silu" {
        return Err(format!("moonshine_streaming: unsupported decoder activation '{}'", dec_act));
    }
    if dec_heads == 0 || dec_kv_heads != dec_heads || dec_heads * dec_dk != dec_d || dec_dk % 2 != 0 {
        return Err(String::from("moonshine_streaming: bad decoder head configuration"));
    }

    let partial_rotary = g.get_f64("stt.moonshine_streaming.partial_rotary_factor").unwrap_or(0.8) as f32;
    let rotary_dim = ((dec_dk as f32 * partial_rotary) as usize) & !1usize;
    if rotary_dim == 0 || rotary_dim > dec_dk {
        return Err(format!("moonshine_streaming: bad rotary_dim {} for dec_dk {}", rotary_dim, dec_dk));
    }
    let rope_theta = g.get_f64("stt.moonshine_streaming.rope_theta").unwrap_or(10000.0) as f32;
    let cmvn_eps = g.get_f64("stt.moonshine_streaming.cmvn_eps").unwrap_or(1e-6) as f32;
    let adapter_has_proj = g.get_bool("stt.moonshine_streaming.adapter_has_proj").unwrap_or(enc_d != dec_d);
    if !adapter_has_proj && enc_d != dec_d {
        return Err(format!("moonshine_streaming: enc_d {} != dec_d {} without adapter proj", enc_d, dec_d));
    }

    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    let vocab_n = vocab.len();
    let bos = k("decoder_start_token_id")
        .or_else(|_| k("bos_token_id"))
        .or_else(|_| key_usize(g, "tokenizer.ggml.bos_token_id"))?;
    let eos = k("eos_token_id").or_else(|_| key_usize(g, "tokenizer.ggml.eos_token_id"))?;

    let enc_d_pad = enc_d.div_ceil(8) * 8;
    let frame_len_pad = frame_len.div_ceil(8) * 8;
    let conv2_c_in_pad = (2 * enc_d).div_ceil(8) * 8;

    let comp_log_k = host(g, src, "enc.embedder.comp.log_k", &[1])?[0];
    let comp_k = comp_log_k.exp();

    let zero_enc = if let Some(w) = ops.take_cached(1, enc_d, DType::F32) {
        w
    } else {
        ops.weight_f32(&vec![0.0f32; enc_d], 1, enc_d).map_err(|e| format!("zero_enc: {}", e))?
    };
    let zero_dec = if let Some(w) = ops.take_cached(1, dec_d, DType::F32) {
        w
    } else {
        ops.weight_f32(&vec![0.0f32; dec_d], 1, dec_d).map_err(|e| format!("zero_dec: {}", e))?
    };

    let embed_linear_w = load_padded_mat(g, src, ops, "enc.embedder.linear.weight", enc_d, frame_len, frame_len_pad)?;
    let conv1_w = load_conv1d_k5(g, src, ops, "enc.embedder.conv1.weight", 2 * enc_d, enc_d, enc_d_pad)?;
    let conv1_b = vecw(g, src, ops, "enc.embedder.conv1.bias", 2 * enc_d)?;
    let conv2_w = load_conv1d_k5(g, src, ops, "enc.embedder.conv2.weight", enc_d, 2 * enc_d, conv2_c_in_pad)?;
    let conv2_b = vecw(g, src, ops, "enc.embedder.conv2.bias", enc_d)?;

    let mut enc_layers = Vec::with_capacity(enc_n_layers);
    for l in 0..enc_n_layers {
        let p = |s: &str| format!("enc.blocks.{}.{}", l, s);
        let (left_window, right_window) = sliding_windows[l];
        enc_layers.push(EncLayer {
            norm_attn: vecw(g, src, ops, &p("norm_attn.weight"), enc_d)?,
            qkv: load_stacked_padded_qkv(
                g,
                src,
                ops,
                &p("attn.q.weight"),
                &p("attn.k.weight"),
                &p("attn.v.weight"),
                enc_attn_d,
                enc_d,
                enc_d_pad,
            )?,
            out: mat(g, src, ops, &p("attn.out.weight"), &[enc_attn_d as u64, enc_d as u64], enc_d, enc_attn_d)?,
            norm_ffn: vecw(g, src, ops, &p("norm_ffn.weight"), enc_d)?,
            fc1: load_padded_mat(g, src, ops, &p("ffn.fc1.weight"), enc_ffn_d, enc_d, enc_d_pad)?,
            fc1_b: vecw(g, src, ops, &p("ffn.fc1.bias"), enc_ffn_d)?,
            fc2: mat(g, src, ops, &p("ffn.fc2.weight"), &[enc_ffn_d as u64, enc_d as u64], enc_d, enc_ffn_d)?,
            fc2_b: vecw(g, src, ops, &p("ffn.fc2.bias"), enc_d)?,
            left_window,
            right_window,
        });
    }
    let enc_final_norm = vecw(g, src, ops, "enc.final_norm.weight", enc_d)?;

    let adapter_pos_emb = HostRows::from_gguf(g, src, "adapter.pos_emb.weight", max_pos, enc_d)?;
    let adapter_proj = if adapter_has_proj {
        Some(load_padded_mat(g, src, ops, "adapter.proj.weight", dec_d, enc_d, enc_d_pad)?)
    } else {
        None
    };

    let dec_d64 = dec_d as u64;
    let dec_embed_rows = HostRows::from_gguf(g, src, "dec.token_embd.weight", vocab_n, dec_d)?;
    let dec_lm_head = mat(g, src, ops, "dec.lm_head.weight", &[dec_d64, vocab_n as u64], vocab_n, dec_d)?;

    let mut dec_layers = Vec::with_capacity(dec_n_layers);
    for l in 0..dec_n_layers {
        let p = |s: &str| format!("dec.blocks.{}.{}", l, s);
        dec_layers.push(DecLayer {
            norm_self: vecw(g, src, ops, &p("norm_self.weight"), dec_d)?,
            self_q: mat(g, src, ops, &p("self_attn.q.weight"), &[dec_d64, dec_d64], dec_d, dec_d)?,
            self_kv: stacked_kv(g, src, ops, &p("self_attn.k.weight"), &p("self_attn.v.weight"), dec_d)?,
            self_out: mat(g, src, ops, &p("self_attn.out.weight"), &[dec_d64, dec_d64], dec_d, dec_d)?,
            norm_cross: vecw(g, src, ops, &p("norm_cross.weight"), dec_d)?,
            cross_q: mat(g, src, ops, &p("cross_attn.q.weight"), &[dec_d64, dec_d64], dec_d, dec_d)?,
            cross_kv: stacked_kv(g, src, ops, &p("cross_attn.k.weight"), &p("cross_attn.v.weight"), dec_d)?,
            cross_out: mat(g, src, ops, &p("cross_attn.out.weight"), &[dec_d64, dec_d64], dec_d, dec_d)?,
            norm_ffn: vecw(g, src, ops, &p("norm_ffn.weight"), dec_d)?,
            ff_up: load_swapped_halves_mat(g, src, ops, &p("ffn.fc1.weight"), dec_ffn_d, dec_d)?,
            ff_up_b: load_swapped_halves_vec(g, src, ops, &p("ffn.fc1.bias"), dec_ffn_d)?,
            ff_down: mat(g, src, ops, &p("ffn.fc2.weight"), &[dec_ffn_d as u64, dec_d64], dec_d, dec_ffn_d)?,
            ff_down_b: vecw(g, src, ops, &p("ffn.fc2.bias"), dec_d)?,
        });
    }
    let dec_final_norm = vecw(g, src, ops, "dec.final_norm.weight", dec_d)?;

    Ok(MoonshineStreaming {
        sample_rate,
        enc_d,
        enc_d_pad,
        enc_heads,
        enc_dk,
        enc_attn_d,
        enc_ffn_d,
        frame_len,
        frame_len_pad,
        conv2_c_in_pad,
        cmvn_eps,
        comp_k,
        dec_d,
        dec_heads,
        dec_dk,
        dec_ffn_d,
        rotary_dim,
        rope_theta,
        max_pos,
        vocab_n,
        bos,
        eos,
        zero_enc,
        zero_dec,
        embed_linear_w,
        conv1_w,
        conv1_b,
        conv2_w,
        conv2_b,
        enc_layers,
        enc_final_norm,
        adapter_pos_emb,
        adapter_proj,
        dec_embed_rows,
        dec_lm_head,
        dec_layers,
        dec_final_norm,
        vocab,
    })
}

impl MoonshineStreaming {
    /// Raw PCM samples per encoder output frame (`4 * frame_len`, e.g. 320 at 16 kHz = 20 ms).
    #[inline]
    pub fn samples_per_enc_frame(&self) -> usize {
        4 * self.frame_len
    }

    /// Cumulative left-context in encoder frames across all encoder layers: `sum_i (left_i - 1)`.
    pub fn cumulative_left_context(&self) -> usize {
        self.enc_layers.iter().map(|l| l.left_window.saturating_sub(1)).sum()
    }

    /// Cumulative right-context (lookahead) in encoder frames across all encoder layers: `sum_i max(0, right_i - 1)`.
    pub fn cumulative_right_context(&self) -> usize {
        self.enc_layers.iter().map(|l| l.right_window.saturating_sub(1)).sum()
    }

    /// Maximum tokens to generate for `t_enc` encoder frames (duration budget clamped by `max_pos`).
    pub fn max_tokens_for(&self, t_enc: usize) -> usize {
        let samples = (t_enc as u64) * (self.samples_per_enc_frame() as u64);
        let budget = ((samples * 13) / (2 * (self.sample_rate.max(1) as u64)) + 24) as usize;
        budget.clamp(24, self.max_pos)
    }

    /// Maximum staging bytes needed on Vulkan for a plan with encoder window capacity `cap_enc_win`.
    pub fn staging_bytes(&self, cap_enc_win: usize) -> u64 {
        let frames_bytes = (4 * cap_enc_win * self.frame_len_pad * 4) as u64;
        let pos_bytes = (cap_enc_win * self.enc_d * 4) as u64;
        let adapted_bytes = (cap_enc_win * self.dec_d * 4) as u64;
        frames_bytes.max(pos_bytes).max(adapted_bytes)
    }

    /// Maximum staging bytes needed on Vulkan for a stateful [`StreamPlan`].
    pub fn stream_staging_bytes(&self, cap_chunk: usize) -> u64 {
        let cap_out = cap_chunk + self.cumulative_right_context();
        let frames_bytes = (4 * cap_chunk * self.frame_len_pad * 4) as u64;
        let pos_bytes = (cap_out * self.enc_d * 4) as u64;
        let conv1_bytes = (4 * self.enc_d_pad * 4) as u64;
        let conv2_bytes = (4 * self.conv2_c_in_pad * 4) as u64;
        frames_bytes.max(pos_bytes).max(conv1_bytes).max(conv2_bytes)
    }

    /// Allocate a stateful incremental streaming plan (conv tails, per-layer
    /// sliding-window KV/lookahead buffers, encoder workspace, and persistent
    /// decoder cross-KV / self-KV caches) in one arena.
    pub fn stream_plan(&self, ops: &mut dyn Ops, cap_chunk: usize, cap_cross: usize, cap_dec: usize) -> Result<StreamPlan, EngineError> {
        let cap_chunk = cap_chunk.max(1);
        let r_total = self.cumulative_right_context();
        let cap_out = cap_chunk + r_total;
        let cap_cross = cap_cross.clamp(1, self.max_pos);
        let cap_dec = cap_dec.clamp(1, self.max_pos);

        let max_left_ctx = self.enc_layers.iter().map(|l| l.left_window.saturating_sub(1)).max().unwrap_or(0);
        let cap_frames = 4 * cap_chunk;
        let cap_t1 = 2 * cap_chunk;
        let u1_len = cap_t1 * (5 * self.enc_d_pad);
        let u2_len = cap_chunk * (5 * self.conv2_c_in_pad);
        let enc_ff_len = cap_out * self.enc_ffn_d;
        let scratch_len = u1_len.max(u2_len).max(enc_ff_len).max(1);
        let cap_layer_kv = max_left_ctx + cap_out;

        let arena = ops.arena_create();
        let mut make = || -> Result<StreamPlan, EngineError> {
            let conv1_hist_len = 4 * self.enc_d_pad;
            let conv1_hist = ops.buffer(arena, conv1_hist_len)?;
            ops.write(conv1_hist, &vec![0.0f32; conv1_hist_len])?;

            let conv2_hist_len = 4 * self.conv2_c_in_pad;
            let conv2_hist = ops.buffer(arena, conv2_hist_len)?;
            ops.write(conv2_hist, &vec![0.0f32; conv2_hist_len])?;

            let mut layers = Vec::with_capacity(self.enc_layers.len());
            for l in &self.enc_layers {
                let left_ctx = l.left_window.saturating_sub(1);
                let lookahead = l.right_window.saturating_sub(1);
                let kv_cap = (left_ctx + lookahead).max(1);
                let kv_buf = ops.buffer(arena, kv_cap * 3 * self.enc_attn_d)?;
                let pend_x = if lookahead > 0 {
                    Some(ops.buffer(arena, lookahead * self.enc_d)?)
                } else {
                    None
                };
                layers.push(StreamLayerState { kv_buf, kv_len: 0, pend_x, pending_len: 0 });
            }

            let frames = ops.buffer(arena, cap_frames * self.frame_len_pad)?;
            let lin = ops.buffer(arena, cap_frames * self.enc_d)?;
            let lin_conv1_len = (4 + cap_frames) * self.enc_d_pad;
            let lin_conv1_in = ops.buffer(arena, lin_conv1_len)?;
            if self.enc_d != self.enc_d_pad {
                ops.write(lin_conv1_in, &vec![0.0f32; lin_conv1_len])?;
            }
            let enc_scratch = ops.buffer(arena, scratch_len)?;
            let c1 = ops.buffer(arena, cap_t1 * 2 * self.enc_d)?;
            let c1_conv2_len = (4 + cap_t1) * self.conv2_c_in_pad;
            let c1_conv2_in = ops.buffer(arena, c1_conv2_len)?;
            if 2 * self.enc_d != self.conv2_c_in_pad {
                ops.write(c1_conv2_in, &vec![0.0f32; c1_conv2_len])?;
            }
            let work_x = ops.buffer(arena, cap_out * self.enc_d)?;
            let layer_x = ops.buffer(arena, cap_out * self.enc_d)?;
            let enc_h = ops.buffer(arena, cap_out * self.enc_d)?;
            let enc_h_pad = if self.enc_d != self.enc_d_pad {
                let len = cap_out * self.enc_d_pad;
                let b = ops.buffer(arena, len)?;
                ops.write(b, &vec![0.0f32; len])?;
                Some(b)
            } else {
                None
            };
            let layer_qkv = ops.buffer(arena, cap_layer_kv * 3 * self.enc_attn_d)?;
            let layer_att = ops.buffer(arena, cap_layer_kv * self.enc_attn_d)?;
            let enc_out = ops.buffer(arena, cap_out * self.enc_d)?;
            let pos_buf = ops.buffer(arena, cap_out * self.enc_d)?;
            let adapted = if self.adapter_proj.is_some() {
                Some(ops.buffer(arena, cap_out * self.dec_d)?)
            } else {
                None
            };

            let dec_d = self.dec_d;
            let mut cross = Vec::with_capacity(self.dec_layers.len());
            let mut selfkv = Vec::with_capacity(self.dec_layers.len());
            for _ in 0..self.dec_layers.len() {
                cross.push(ops.buffer(arena, cap_cross * 2 * dec_d)?);
                selfkv.push(ops.buffer(arena, cap_dec * 2 * dec_d)?);
            }
            let dec_rope = ops.buffer(arena, cap_dec * self.dec_dk)?;
            let dec_table = build_rope_table(cap_dec, self.dec_dk, self.rotary_dim, self.rope_theta);
            ops.write(dec_rope, &dec_table)?;

            let dec_x = ops.buffer(arena, dec_d)?;
            let dec_h = ops.buffer(arena, dec_d)?;
            let dec_q = ops.buffer(arena, dec_d)?;
            let dec_att = ops.buffer(arena, dec_d)?;
            let dec_ff2 = ops.buffer(arena, 2 * self.dec_ffn_d)?;
            let dec_ff = ops.buffer(arena, self.dec_ffn_d)?;
            let logits = ops.buffer(arena, self.vocab_n + 1)?;

            Ok(StreamPlan {
                arena,
                cap_chunk,
                cap_out,
                cap_cross,
                cap_dec,
                conv1_hist,
                conv2_hist,
                layers,
                frames,
                lin,
                lin_conv1_in,
                enc_scratch,
                c1,
                c1_conv2_in,
                work_x,
                layer_x,
                enc_h,
                enc_h_pad,
                layer_qkv,
                layer_att,
                enc_out,
                pos_buf,
                adapted,
                cross,
                selfkv,
                dec_rope,
                dec_x,
                dec_h,
                dec_q,
                dec_att,
                dec_ff2,
                dec_ff,
                logits,
            })
        };
        match make() {
            Ok(p) => Ok(p),
            Err(e) => {
                ops.arena_free(arena);
                Err(e)
            }
        }
    }

    /// Reset all streaming encoder state (conv histories and per-layer KV/lookahead)
    /// for a fresh utterance without reallocating the arena.
    pub fn reset_stream_state(&self, ops: &mut dyn Ops, plan: &mut StreamPlan) -> Result<(), EngineError> {
        ops.write(plan.conv1_hist, &vec![0.0f32; 4 * self.enc_d_pad])?;
        ops.write(plan.conv2_hist, &vec![0.0f32; 4 * self.conv2_c_in_pad])?;
        for st in &mut plan.layers {
            st.kv_len = 0;
            st.pending_len = 0;
        }
        Ok(())
    }

    /// Predict how many encoder frames will exit the final encoder layer when
    /// `n_conv2_in` new conv2 frames enter layer 0 (with `flush = true` draining
    /// all lookahead buffers).
    pub fn predict_stream_emit(&self, plan: &StreamPlan, n_conv2_in: usize, flush: bool) -> usize {
        let mut cur = n_conv2_in;
        for (l, st) in self.enc_layers.iter().zip(plan.layers.iter()) {
            let lookahead = if flush { 0 } else { l.right_window.saturating_sub(1) };
            cur = (st.pending_len + cur).saturating_sub(lookahead);
        }
        cur
    }

    /// Queue one incremental streaming step:
    /// - If `t_frames > 0`: runs linear+SiLU, stateful causal conv1+SiLU, and
    ///   stateful causal conv2 on the `t_frames` new embedder frames in `plan.frames`.
    /// - Runs every encoder layer using its cached sliding-window KV and lookahead
    ///   buffers (updating state in place). When `flush` is true, drains all
    ///   buffered lookahead frames across all layers.
    /// - If any frames exit the final encoder layer (`n_emit > 0`), runs final LN,
    ///   adds `plan.pos_buf` (pre-loaded with `adapter_pos_emb[abs_emit_start..]`),
    ///   applies optional `adapter_proj`, and projects cross-attention K/V directly
    ///   into `plan.cross[li][abs_emit_start..]`.
    ///
    /// Returns `n_emit`.
    pub fn queue_stream_step(
        &self,
        ops: &mut dyn Ops,
        plan: &mut StreamPlan,
        t_frames: usize,
        abs_emit_start: usize,
        flush: bool,
    ) -> Result<usize, EngineError> {
        let enc_d = self.enc_d;
        let enc_d_pad = self.enc_d_pad;
        let enc_attn_d = self.enc_attn_d;
        let conv2_c = self.conv2_c_in_pad;

        let mut cur_n = if t_frames > 0 {
            let t1 = causal_s2_out(t_frames);
            let t_enc_in = causal_s2_out(t1);
            debug_assert!(t_enc_in <= plan.cap_chunk);

            // Linear + SiLU -> prepend 4-frame conv1_hist -> unfold1d(pad=0) -> conv1 + SiLU.
            ops.copy(plan.conv1_hist, plan.lin_conv1_in, 4 * enc_d_pad)?;
            if enc_d == enc_d_pad {
                ops.matmul(plan.frames, &self.embed_linear_w, None, plan.lin_conv1_in.view(4 * enc_d), t_frames, Act::Silu, 0.0);
            } else {
                ops.matmul(plan.frames, &self.embed_linear_w, None, plan.lin, t_frames, Act::Silu, 0.0);
                ops.copy_cols(plan.lin, plan.lin_conv1_in.view(4 * enc_d_pad), t_frames, enc_d, enc_d, enc_d_pad, 0);
            }
            ops.copy(plan.lin_conv1_in.view(t_frames * enc_d_pad), plan.conv1_hist, 4 * enc_d_pad)?;
            ops.unfold1d(plan.lin_conv1_in, plan.enc_scratch, 4 + t_frames, enc_d_pad, 5, 2, 0, false);

            // Conv1 -> prepend 4-frame conv2_hist -> unfold1d(pad=0) -> conv2 (no SiLU).
            ops.copy(plan.conv2_hist, plan.c1_conv2_in, 4 * conv2_c)?;
            if 2 * enc_d == conv2_c {
                ops.matmul(plan.enc_scratch, &self.conv1_w, Some(&self.conv1_b), plan.c1_conv2_in.view(4 * conv2_c), t1, Act::Silu, 0.0);
            } else {
                ops.matmul(plan.enc_scratch, &self.conv1_w, Some(&self.conv1_b), plan.c1, t1, Act::Silu, 0.0);
                ops.copy_cols(plan.c1, plan.c1_conv2_in.view(4 * conv2_c), t1, 2 * enc_d, 2 * enc_d, conv2_c, 0);
            }
            ops.copy(plan.c1_conv2_in.view(t1 * conv2_c), plan.conv2_hist, 4 * conv2_c)?;
            ops.unfold1d(plan.c1_conv2_in, plan.enc_scratch, 4 + t1, conv2_c, 5, 2, 0, false);
            ops.matmul(plan.enc_scratch, &self.conv2_w, Some(&self.conv2_b), plan.work_x, t_enc_in, Act::None, 0.0);
            t_enc_in
        } else {
            0
        };

        // Run each encoder layer incrementally with its sliding KV + lookahead buffer.
        for (l, st) in self.enc_layers.iter().zip(plan.layers.iter_mut()) {
            let left_ctx = l.left_window.saturating_sub(1);
            let lookahead = if flush { 0 } else { l.right_window.saturating_sub(1) };
            let prev_kv = st.kv_len;
            let prev_pend = st.pending_len;

            if cur_n == 0 && !(flush && prev_pend > 0) {
                continue;
            }

            // Assemble layer_qkv: [cached kv_buf (prev_kv); newly projected qkv (cur_n)].
            if prev_kv > 0 {
                ops.copy(st.kv_buf, plan.layer_qkv, prev_kv * 3 * enc_attn_d)?;
            }
            if cur_n > 0 {
                ops.layer_norm(plan.work_x, plan.enc_h, cur_n, enc_d, &l.norm_attn, &self.zero_enc, LN_EPS);
                let qkv_in = if let Some(pad_buf) = plan.enc_h_pad {
                    ops.copy_cols(plan.enc_h, pad_buf, cur_n, enc_d, enc_d, enc_d_pad, 0);
                    pad_buf
                } else {
                    plan.enc_h
                };
                ops.matmul(qkv_in, &l.qkv, None, plan.layer_qkv.view(prev_kv * 3 * enc_attn_d), cur_n, Act::None, 0.0);
            }
            let total_kv = prev_kv + cur_n;

            // Assemble layer_x: [pending_x (prev_pend); work_x (cur_n)].
            if prev_pend > 0 {
                if let Some(pb) = st.pend_x {
                    ops.copy(pb, plan.layer_x, prev_pend * enc_d)?;
                }
            }
            if cur_n > 0 {
                ops.copy(plan.work_x, plan.layer_x.view(prev_pend * enc_d), cur_n * enc_d)?;
            }

            let total_x = prev_pend + cur_n;
            let n_emit = total_x.saturating_sub(lookahead);
            let new_pend = total_x - n_emit;

            if n_emit > 0 {
                let q0 = prev_kv - prev_pend;
                ops.attention_window(plan.layer_qkv, plan.layer_att, total_kv, self.enc_heads, self.enc_dk, l.left_window, l.right_window);
                ops.matmul(plan.layer_att.view(q0 * enc_attn_d), &l.out, None, plan.layer_x, n_emit, Act::None, 1.0);

                ops.layer_norm(plan.layer_x, plan.enc_h, n_emit, enc_d, &l.norm_ffn, &self.zero_enc, LN_EPS);
                let ff_in = if let Some(pad_buf) = plan.enc_h_pad {
                    ops.copy_cols(plan.enc_h, pad_buf, n_emit, enc_d, enc_d, enc_d_pad, 0);
                    pad_buf
                } else {
                    plan.enc_h
                };
                ops.matmul(ff_in, &l.fc1, Some(&l.fc1_b), plan.enc_scratch, n_emit, Act::Gelu, 0.0);
                ops.matmul(plan.enc_scratch, &l.fc2, Some(&l.fc2_b), plan.layer_x, n_emit, Act::None, 1.0);
            }

            // Persist trailing lookahead inputs & sliding KV window for next step.
            if new_pend > 0 {
                if let Some(pb) = st.pend_x {
                    ops.copy(plan.layer_x.view(n_emit * enc_d), pb, new_pend * enc_d)?;
                }
            }
            if flush {
                st.kv_len = 0;
                st.pending_len = 0;
            } else {
                let new_kv = (left_ctx + new_pend).min(total_kv);
                if new_kv > 0 {
                    ops.copy(plan.layer_qkv.view((total_kv - new_kv) * 3 * enc_attn_d), st.kv_buf, new_kv * 3 * enc_attn_d)?;
                }
                st.kv_len = new_kv;
                st.pending_len = new_pend;
            }

            if n_emit > 0 {
                ops.copy(plan.layer_x, plan.work_x, n_emit * enc_d)?;
            }
            cur_n = n_emit;
        }

        if cur_n == 0 {
            return Ok(0);
        }

        // Clamp emitted frames to adapter position table capacity if needed.
        let n_emit = cur_n.min(plan.cap_cross.saturating_sub(abs_emit_start));
        if n_emit == 0 {
            return Ok(0);
        }

        // Final encoder LN + adapter + incremental cross-KV write into plan.cross[li][abs_emit_start..].
        ops.layer_norm(plan.work_x, plan.enc_out, n_emit, enc_d, &self.enc_final_norm, &self.zero_enc, LN_EPS);
        ops.add_to(plan.enc_out, plan.pos_buf, n_emit * enc_d);

        let adapted_buf = if let (Some(proj), Some(out_buf)) = (&self.adapter_proj, plan.adapted) {
            let proj_in = if let Some(pad_buf) = plan.enc_h_pad {
                ops.copy_cols(plan.pos_buf, pad_buf, n_emit, enc_d, enc_d, enc_d_pad, 0);
                pad_buf
            } else {
                plan.pos_buf
            };
            ops.matmul(proj_in, proj, None, out_buf, n_emit, Act::None, 0.0);
            out_buf
        } else {
            plan.pos_buf
        };

        let dec_d = self.dec_d;
        for (l, c) in self.dec_layers.iter().zip(plan.cross.iter()) {
            ops.matmul(adapted_buf, &l.cross_kv, None, c.view(abs_emit_start * 2 * dec_d), n_emit, Act::None, 0.0);
        }
        Ok(n_emit)
    }

    /// Greedy autoregressive decoding against a [`StreamPlan`]'s accumulated cross-KV cache.
    pub fn greedy_stream(
        &self,
        ops: &mut dyn Ops,
        plan: &StreamPlan,
        t_enc: usize,
        max_tokens: usize,
        host: &mut Vec<f32>,
    ) -> Result<Vec<usize>, EngineError> {
        let d = self.dec_d;
        let dk = self.dec_dk;
        let limit = max_tokens.min(plan.cap_dec).min(self.max_pos).max(1);
        host.resize(d, 0.0);

        let mut tok = self.bos;
        let mut out: Vec<usize> = Vec::new();
        let mut hit_eos = false;
        let mut repeating = false;
        for pos in 0..limit {
            self.dec_embed_rows.row(tok.min(self.vocab_n - 1), &mut host[..d]);
            ops.upload(plan.dec_x, &host[..d])?;

            let rope_pos = plan.dec_rope.view(pos * dk);
            for (li, l) in self.dec_layers.iter().enumerate() {
                let kv = plan.selfkv[li];
                let kv_cur = kv.view(pos * 2 * d);

                ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &l.norm_self, &self.zero_dec, LN_EPS);
                ops.matmul(plan.dec_h, &l.self_q, None, plan.dec_q, 1, Act::None, 0.0);
                ops.matmul(plan.dec_h, &l.self_kv, None, kv_cur, 1, Act::None, 0.0);
                ops.rope_interleaved(plan.dec_q, plan.dec_q, 1, self.dec_heads, dk, rope_pos);
                ops.rope_interleaved(kv_cur, kv_cur, 1, self.dec_heads, dk, rope_pos);
                ops.mha(plan.dec_q, d, kv, kv.view(d), 2 * d, plan.dec_att, 1, pos + 1, self.dec_heads, dk, Some(pos));
                ops.matmul(plan.dec_att, &l.self_out, None, plan.dec_x, 1, Act::None, 1.0);

                ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &l.norm_cross, &self.zero_dec, LN_EPS);
                ops.matmul(plan.dec_h, &l.cross_q, None, plan.dec_q, 1, Act::None, 0.0);
                let c = plan.cross[li];
                ops.mha(plan.dec_q, d, c, c.view(d), 2 * d, plan.dec_att, 1, t_enc, self.dec_heads, dk, None);
                ops.matmul(plan.dec_att, &l.cross_out, None, plan.dec_x, 1, Act::None, 1.0);

                ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &l.norm_ffn, &self.zero_dec, LN_EPS);
                ops.matmul(plan.dec_h, &l.ff_up, Some(&l.ff_up_b), plan.dec_ff2, 1, Act::None, 0.0);
                ops.swiglu(plan.dec_ff2, plan.dec_ff, 1, self.dec_ffn_d);
                ops.matmul(plan.dec_ff, &l.ff_down, Some(&l.ff_down_b), plan.dec_x, 1, Act::None, 1.0);
            }
            ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &self.dec_final_norm, &self.zero_dec, LN_EPS);
            ops.matmul(plan.dec_h, &self.dec_lm_head, None, plan.logits, 1, Act::None, 0.0);

            let next = ops.argmax(plan.logits, self.vocab_n)?;
            if next == self.eos {
                hit_eos = true;
                break;
            }
            out.push(next);
            if stop_on_repetition(&mut out) {
                repeating = true;
                break;
            }
            tok = next;
        }
        if !hit_eos && !repeating {
            trim_repetition_at_budget_stop(&mut out);
        }
        Ok(out)
    }

    /// Allocate activation buffers in one arena for encoder windows up to `cap_enc_win`
    /// frames, cross-attention KV cache up to `cap_cross` frames, and decoder self-KV up to
    /// `cap_dec` tokens.
    pub fn plan(&self, ops: &mut dyn Ops, cap_enc_win: usize, cap_cross: usize, cap_dec: usize) -> Result<Plan, EngineError> {
        let cap_enc_win = cap_enc_win.max(1);
        let cap_cross = cap_cross.clamp(1, self.max_pos);
        let cap_dec = cap_dec.clamp(1, self.max_pos);

        let cap_frames = 4 * cap_enc_win;
        let cap_t1 = 2 * cap_enc_win;
        let u1_len = (cap_t1 + 2) * (5 * self.enc_d_pad);
        let u2_len = (cap_enc_win + 2) * (5 * self.conv2_c_in_pad);
        let enc_ff_len = cap_enc_win * self.enc_ffn_d;
        let scratch_len = u1_len.max(u2_len).max(enc_ff_len);

        let arena = ops.arena_create();
        let mut make = || -> Result<Plan, EngineError> {
            let frames = ops.buffer(arena, cap_frames * self.frame_len_pad)?;
            let lin = ops.buffer(arena, cap_frames * self.enc_d)?;
            let lin_pad = if self.enc_d != self.enc_d_pad {
                let len = cap_frames * self.enc_d_pad;
                let b = ops.buffer(arena, len)?;
                ops.write(b, &vec![0.0f32; len])?;
                Some(b)
            } else {
                None
            };
            let enc_scratch = ops.buffer(arena, scratch_len)?;
            let c1 = ops.buffer(arena, cap_t1 * 2 * self.enc_d)?;
            let c1_pad = if 2 * self.enc_d != self.conv2_c_in_pad {
                let len = cap_t1 * self.conv2_c_in_pad;
                let b = ops.buffer(arena, len)?;
                ops.write(b, &vec![0.0f32; len])?;
                Some(b)
            } else {
                None
            };
            let enc_x = ops.buffer(arena, cap_enc_win * self.enc_d)?;
            let enc_h = ops.buffer(arena, cap_enc_win * self.enc_d)?;
            let enc_h_pad = if self.enc_d != self.enc_d_pad {
                let len = cap_enc_win * self.enc_d_pad;
                let b = ops.buffer(arena, len)?;
                ops.write(b, &vec![0.0f32; len])?;
                Some(b)
            } else {
                None
            };
            let enc_qkv = ops.buffer(arena, cap_enc_win * 3 * self.enc_attn_d)?;
            let enc_att = ops.buffer(arena, cap_enc_win * self.enc_attn_d)?;
            let enc_out = ops.buffer(arena, cap_enc_win * self.enc_d)?;
            let pos_buf = ops.buffer(arena, cap_enc_win * self.enc_d)?;
            let adapted = if self.adapter_proj.is_some() {
                Some(ops.buffer(arena, cap_enc_win * self.dec_d)?)
            } else {
                None
            };

            let dec_d = self.dec_d;
            let mut cross = Vec::with_capacity(self.dec_layers.len());
            let mut selfkv = Vec::with_capacity(self.dec_layers.len());
            for _ in 0..self.dec_layers.len() {
                cross.push(ops.buffer(arena, cap_cross * 2 * dec_d)?);
                selfkv.push(ops.buffer(arena, cap_dec * 2 * dec_d)?);
            }
            let dec_rope = ops.buffer(arena, cap_dec * self.dec_dk)?;
            let dec_table = build_rope_table(cap_dec, self.dec_dk, self.rotary_dim, self.rope_theta);
            ops.write(dec_rope, &dec_table)?;

            let dec_x = ops.buffer(arena, dec_d)?;
            let dec_h = ops.buffer(arena, dec_d)?;
            let dec_q = ops.buffer(arena, dec_d)?;
            let dec_att = ops.buffer(arena, dec_d)?;
            let dec_ff2 = ops.buffer(arena, 2 * self.dec_ffn_d)?;
            let dec_ff = ops.buffer(arena, self.dec_ffn_d)?;
            let logits = ops.buffer(arena, self.vocab_n + 1)?;

            Ok(Plan {
                arena,
                cap_enc_win,
                cap_cross,
                cap_dec,
                frames,
                lin,
                lin_pad,
                enc_scratch,
                c1,
                c1_pad,
                enc_x,
                enc_h,
                enc_h_pad,
                enc_qkv,
                enc_att,
                enc_out,
                pos_buf,
                adapted,
                cross,
                selfkv,
                dec_rope,
                dec_x,
                dec_h,
                dec_q,
                dec_att,
                dec_ff2,
                dec_ff,
                logits,
            })
        };
        match make() {
            Ok(p) => Ok(p),
            Err(e) => {
                ops.arena_free(arena);
                Err(e)
            }
        }
    }

    /// Compute per-frame CMVN + `asinh(exp(log_k) * x)` on host PCM into `out` (`[t_frames][frame_len_pad]`).
    /// Right-pads any trailing partial frame with zeros. Returns `t_frames`.
    pub fn frontend_frames(&self, pcm: &[f32], out: &mut Vec<f32>, par: &dyn Parallel) -> usize {
        if pcm.is_empty() {
            return 0;
        }
        let fl = self.frame_len;
        let fl_pad = self.frame_len_pad;
        let t_frames = pcm.len().div_ceil(fl);
        out.resize(t_frames * fl_pad, 0.0);

        let eps = self.cmvn_eps as f64;
        let comp_k = self.comp_k;
        let parts = (par.threads() * 2).min(t_frames).max(1);
        rows_mut(par, &mut out[..t_frames * fl_pad], fl_pad, t_frames, parts, &|first, chunk| {
            for (r, row) in chunk.chunks_mut(fl_pad).enumerate() {
                let f = first + r;
                let s0 = f * fl;
                let s1 = (s0 + fl).min(pcm.len());
                let valid = s1 - s0;

                let mut sum = 0.0f64;
                for &v in &pcm[s0..s1] {
                    sum += v as f64;
                }
                let mean = sum / (fl as f64);

                let mut var = 0.0f64;
                for &v in &pcm[s0..s1] {
                    let d = v as f64 - mean;
                    var += d * d;
                }
                if valid < fl {
                    var += ((fl - valid) as f64) * mean * mean;
                }
                let inv_std = 1.0 / (var / (fl as f64) + eps).sqrt();

                for i in 0..valid {
                    let norm = ((pcm[s0 + i] as f64 - mean) * inv_std) as f32;
                    row[i] = (norm * comp_k).asinh();
                }
                if valid < fl {
                    let z = ((-mean) * inv_std) as f32;
                    let zv = (z * comp_k).asinh();
                    for i in valid..fl {
                        row[i] = zv;
                    }
                }
                for i in fl..fl_pad {
                    row[i] = 0.0;
                }
            }
        });
        t_frames
    }

    /// Fill `out` with `adapter_pos_emb` rows `[abs_start .. abs_start + n_emit)` (`[n_emit][enc_d]`).
    pub fn fill_pos_emb(&self, abs_start: usize, n_emit: usize, out: &mut Vec<f32>) {
        let d = self.enc_d;
        out.resize(n_emit * d, 0.0);
        for i in 0..n_emit {
            let pos = (abs_start + i).min(self.max_pos - 1);
            self.adapter_pos_emb.row(pos, &mut out[i * d..(i + 1) * d]);
        }
    }

    /// Queue the encoder frontend (linear + SiLU, causal conv1 + SiLU, causal conv2),
    /// all sliding-window encoder layers, and final encoder LayerNorm.
    /// Reads `t_frames` rows from `plan.frames` and writes `t_enc` rows into `plan.enc_out`.
    pub fn queue_encode_window(&self, ops: &mut dyn Ops, plan: &Plan, t_frames: usize) -> usize {
        let enc_d = self.enc_d;
        let t1 = causal_s2_out(t_frames);
        let t_enc = causal_s2_out(t1);
        debug_assert!(t_enc <= plan.cap_enc_win);

        // Linear (no bias) + SiLU: [t_frames][frame_len_pad] -> [t_frames][enc_d]
        ops.matmul(plan.frames, &self.embed_linear_w, None, plan.lin, t_frames, Act::Silu, 0.0);

        // Causal Conv1 (k=5, s=2, left_pad=4, right_pad=0) + bias + SiLU -> [t1][2*enc_d]
        let conv1_in = if let Some(pad_buf) = plan.lin_pad {
            ops.copy_cols(plan.lin, pad_buf, t_frames, enc_d, enc_d, self.enc_d_pad, 0);
            pad_buf
        } else {
            plan.lin
        };
        ops.unfold1d(conv1_in, plan.enc_scratch, t_frames, self.enc_d_pad, 5, 2, 4, false);
        ops.matmul(plan.enc_scratch, &self.conv1_w, Some(&self.conv1_b), plan.c1, t1, Act::Silu, 0.0);

        // Causal Conv2 (k=5, s=2, left_pad=4, right_pad=0) + bias (NO SiLU) -> [t_enc][enc_d]
        let conv2_in = if let Some(pad_buf) = plan.c1_pad {
            ops.copy_cols(plan.c1, pad_buf, t1, 2 * enc_d, 2 * enc_d, self.conv2_c_in_pad, 0);
            pad_buf
        } else {
            plan.c1
        };
        ops.unfold1d(conv2_in, plan.enc_scratch, t1, self.conv2_c_in_pad, 5, 2, 4, false);
        ops.matmul(plan.enc_scratch, &self.conv2_w, Some(&self.conv2_b), plan.enc_x, t_enc, Act::None, 0.0);

        // Ergodic sliding-window Transformer blocks (no RoPE; unit-offset already folded in LN weights).
        for l in &self.enc_layers {
            ops.layer_norm(plan.enc_x, plan.enc_h, t_enc, enc_d, &l.norm_attn, &self.zero_enc, LN_EPS);
            let qkv_in = if let Some(pad_buf) = plan.enc_h_pad {
                ops.copy_cols(plan.enc_h, pad_buf, t_enc, enc_d, enc_d, self.enc_d_pad, 0);
                pad_buf
            } else {
                plan.enc_h
            };
            ops.matmul(qkv_in, &l.qkv, None, plan.enc_qkv, t_enc, Act::None, 0.0);
            ops.attention_window(plan.enc_qkv, plan.enc_att, t_enc, self.enc_heads, self.enc_dk, l.left_window, l.right_window);
            ops.matmul(plan.enc_att, &l.out, None, plan.enc_x, t_enc, Act::None, 1.0);

            ops.layer_norm(plan.enc_x, plan.enc_h, t_enc, enc_d, &l.norm_ffn, &self.zero_enc, LN_EPS);
            let ff_in = if let Some(pad_buf) = plan.enc_h_pad {
                ops.copy_cols(plan.enc_h, pad_buf, t_enc, enc_d, enc_d, self.enc_d_pad, 0);
                pad_buf
            } else {
                plan.enc_h
            };
            ops.matmul(ff_in, &l.fc1, Some(&l.fc1_b), plan.enc_scratch, t_enc, Act::Gelu, 0.0);
            ops.matmul(plan.enc_scratch, &l.fc2, Some(&l.fc2_b), plan.enc_x, t_enc, Act::None, 1.0);
        }

        ops.layer_norm(plan.enc_x, plan.enc_out, t_enc, enc_d, &self.enc_final_norm, &self.zero_enc, LN_EPS);
        t_enc
    }

    /// Queue adapter (`enc_out[rel_emit..] + pos_buf`, optional `adapter_proj`) and
    /// cross-attention K/V projections directly into `plan.cross[li][abs_emit_start..]`.
    /// Assumes `plan.pos_buf` already holds `adapter_pos_emb[abs_emit_start..abs_emit_start + n_emit]`.
    /// Returns the buffer containing the `[n_emit][dec_d]` adapted frames.
    pub fn queue_adapt_and_cross(
        &self,
        ops: &mut dyn Ops,
        plan: &Plan,
        rel_emit_start: usize,
        abs_emit_start: usize,
        n_emit: usize,
    ) -> Buf {
        let enc_d = self.enc_d;
        let dec_d = self.dec_d;
        debug_assert!(abs_emit_start + n_emit <= plan.cap_cross);

        // pos_buf = pos_emb[abs_emit_start..] + enc_out[rel_emit_start..]
        ops.add_to(plan.enc_out.view(rel_emit_start * enc_d), plan.pos_buf, n_emit * enc_d);

        let adapted_buf = if let (Some(proj), Some(out_buf)) = (&self.adapter_proj, plan.adapted) {
            let proj_in = if let Some(pad_buf) = plan.enc_h_pad {
                ops.copy_cols(plan.pos_buf, pad_buf, n_emit, enc_d, enc_d, self.enc_d_pad, 0);
                pad_buf
            } else {
                plan.pos_buf
            };
            ops.matmul(proj_in, proj, None, out_buf, n_emit, Act::None, 0.0);
            out_buf
        } else {
            plan.pos_buf
        };

        for (l, c) in self.dec_layers.iter().zip(plan.cross.iter()) {
            ops.matmul(adapted_buf, &l.cross_kv, None, c.view(abs_emit_start * 2 * dec_d), n_emit, Act::None, 0.0);
        }
        adapted_buf
    }

    /// Queue one autoregressive decoder step at position `pos` against `t_enc` encoder frames,
    /// reading the token embedding already uploaded to `plan.dec_x` and writing logits to `plan.logits`.
    pub fn queue_decode_step(&self, ops: &mut dyn Ops, plan: &Plan, pos: usize, t_enc: usize) {
        let d = self.dec_d;
        let dk = self.dec_dk;
        let rope_pos = plan.dec_rope.view(pos * dk);

        for (li, l) in self.dec_layers.iter().enumerate() {
            let kv = plan.selfkv[li];
            let kv_cur = kv.view(pos * 2 * d);

            // Causal self-attention with partial interleaved RoPE.
            ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &l.norm_self, &self.zero_dec, LN_EPS);
            ops.matmul(plan.dec_h, &l.self_q, None, plan.dec_q, 1, Act::None, 0.0);
            ops.matmul(plan.dec_h, &l.self_kv, None, kv_cur, 1, Act::None, 0.0);
            ops.rope_interleaved(plan.dec_q, plan.dec_q, 1, self.dec_heads, dk, rope_pos);
            ops.rope_interleaved(kv_cur, kv_cur, 1, self.dec_heads, dk, rope_pos);
            ops.mha(plan.dec_q, d, kv, kv.view(d), 2 * d, plan.dec_att, 1, pos + 1, self.dec_heads, dk, Some(pos));
            ops.matmul(plan.dec_att, &l.self_out, None, plan.dec_x, 1, Act::None, 1.0);

            // Cross-attention against cached encoder K/V (no RoPE).
            ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &l.norm_cross, &self.zero_dec, LN_EPS);
            ops.matmul(plan.dec_h, &l.cross_q, None, plan.dec_q, 1, Act::None, 0.0);
            let c = plan.cross[li];
            ops.mha(plan.dec_q, d, c, c.view(d), 2 * d, plan.dec_att, 1, t_enc, self.dec_heads, dk, None);
            ops.matmul(plan.dec_att, &l.cross_out, None, plan.dec_x, 1, Act::None, 1.0);

            // SwiGLU FFN (fc1 halves already swapped to [gate; value]).
            ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &l.norm_ffn, &self.zero_dec, LN_EPS);
            ops.matmul(plan.dec_h, &l.ff_up, Some(&l.ff_up_b), plan.dec_ff2, 1, Act::None, 0.0);
            ops.swiglu(plan.dec_ff2, plan.dec_ff, 1, self.dec_ffn_d);
            ops.matmul(plan.dec_ff, &l.ff_down, Some(&l.ff_down_b), plan.dec_x, 1, Act::None, 1.0);
        }

        ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &self.dec_final_norm, &self.zero_dec, LN_EPS);
        ops.matmul(plan.dec_h, &self.dec_lm_head, None, plan.logits, 1, Act::None, 0.0);
    }

    /// Greedy autoregressive decoding from `bos` until `eos`, repetition loop, or `max_tokens`.
    pub fn greedy(
        &self,
        ops: &mut dyn Ops,
        plan: &Plan,
        t_enc: usize,
        max_tokens: usize,
        host: &mut Vec<f32>,
    ) -> Result<Vec<usize>, EngineError> {
        let d = self.dec_d;
        let limit = max_tokens.min(plan.cap_dec).min(self.max_pos).max(1);
        host.resize(d, 0.0);

        let mut tok = self.bos;
        let mut out: Vec<usize> = Vec::new();
        let mut hit_eos = false;
        let mut repeating = false;
        for pos in 0..limit {
            self.dec_embed_rows.row(tok.min(self.vocab_n - 1), &mut host[..d]);
            ops.upload(plan.dec_x, &host[..d])?;
            self.queue_decode_step(ops, plan, pos, t_enc);
            let next = ops.argmax(plan.logits, self.vocab_n)?;
            if next == self.eos {
                hit_eos = true;
                break;
            }
            out.push(next);
            if stop_on_repetition(&mut out) {
                repeating = true;
                break;
            }
            tok = next;
        }
        if !hit_eos && !repeating {
            trim_repetition_at_budget_stop(&mut out);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{CpuLoader, CpuOps};
    use crate::kernels::PORTABLE;
    use crate::par::Serial;
    use crate::selftest::Rng;
    use std::sync::Arc;

    #[test]
    fn encoder_frame_counts_match_causal_s2_stack() {
        assert_eq!(encoder_t_enc(0, 80), 0);
        assert_eq!(encoder_t_enc(1, 80), 1);
        assert_eq!(encoder_t_enc(80, 80), 1);
        assert_eq!(encoder_t_enc(320, 80), 1);
        assert_eq!(encoder_t_enc(321, 80), 2);
        // speech_hello.wav: 16454 samples -> 206 frames -> t1=103 -> t_enc=52.
        assert_eq!(encoder_t_enc(16_454, 80), 52);
        // Exact frame multiples: k * 320 samples -> k encoder frames.
        for k in [1usize, 5, 12, 50, 238, 1822] {
            assert_eq!(encoder_t_enc(k * 320, 80), k);
        }
    }

    #[test]
    fn sliding_window_attention_matches_naive_mask() {
        let par: Arc<dyn Parallel> = Arc::new(Serial);
        let loader = CpuLoader::new(par.clone());
        let mut ops = CpuOps::new(loader.finish(), &PORTABLE, par);

        let mut rng = Rng::new(42);
        for &(t, heads, dk, left, right) in [
            (1usize, 4usize, 16usize, 16usize, 4usize),
            (25, 4, 16, 16, 4),
            (25, 4, 16, 16, 0),
            (25, 2, 32, 1, 0),
            (40, 8, 64, 16, 4),
            (40, 8, 64, 16, 0),
        ]
        .iter()
        {
            let d = heads * dk;
            let stride = 3 * d;
            let qkv = rng.fill(t * stride, 1.2);
            let a = ops.arena_create();
            let qkv_b = ops.buffer(a, qkv.len()).unwrap();
            let out_b = ops.buffer(a, t * d).unwrap();
            ops.write(qkv_b, &qkv).unwrap();
            ops.attention_window(qkv_b, out_b, t, heads, dk, left, right);
            let mut got = vec![0.0f32; t * d];
            ops.read(out_b, &mut got).unwrap();
            ops.arena_free(a);

            // Naive reference using the exact HuggingFace/ggml distance predicate:
            // dist = q - k; allowed iff (dist >= 0 && dist < left) || (dist < 0 && -dist < right).
            let scale = 1.0 / (dk as f32).sqrt();
            let mut want = vec![0.0f32; t * d];
            for q in 0..t {
                for h in 0..heads {
                    let mut scores = vec![f32::NEG_INFINITY; t];
                    let mut mx = f32::NEG_INFINITY;
                    for k in 0..t {
                        let dist = q as isize - k as isize;
                        let ok = (dist >= 0 && (dist as usize) < left) || (dist < 0 && ((-dist) as usize) < right);
                        if ok {
                            let mut dot = 0.0f32;
                            for e in 0..dk {
                                dot += qkv[q * stride + h * dk + e] * qkv[k * stride + d + h * dk + e];
                            }
                            let s = dot * scale;
                            scores[k] = s;
                            if s > mx {
                                mx = s;
                            }
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        if s.is_finite() {
                            *s = (*s - mx).exp();
                            sum += *s;
                        } else {
                            *s = 0.0;
                        }
                    }
                    for e in 0..dk {
                        let mut acc = 0.0f32;
                        for k in 0..t {
                            if scores[k] > 0.0 {
                                acc += scores[k] * qkv[k * stride + 2 * d + h * dk + e];
                            }
                        }
                        want[q * d + h * dk + e] = acc / sum;
                    }
                }
            }
            let err = crate::selftest::rel_err(&want, &got);
            assert!(err < 1e-5, "t={} h={} dk={} l={} r={} err={}", t, heads, dk, left, right, err);
        }
    }

    #[test]
    fn detokenize_and_lcp_and_repetition_guard() {
        let vocab: Vec<String> = [
            "<unk>", "<s>", "</s>", "\u{2581}Hello", "\u{2581}world", "!", "<0xC3>", "<0xA9>", "<<ST_1>>",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(detokenize(&vocab, &[1, 3, 4, 5, 8, 2]), "Hello world!");
        assert_eq!(detokenize(&vocab, &[3, 6, 7]), "Hello\u{e9}");

        assert_eq!(longest_common_prefix(&[10, 20, 30, 40], &[10, 20, 99]), 2);
        assert_eq!(longest_common_prefix(&[10, 20], &[10, 20]), 2);
        assert_eq!(longest_common_prefix(&[], &[10]), 0);

        // Normal speech never trips the repetition guard.
        let mut normal: Vec<usize> = (10..50).collect();
        assert!(!stop_on_repetition(&mut normal));
        assert_eq!(normal.len(), 40);

        // 8 copies of an 8-token block (= 64 tokens) trips the guard and trims to 1 copy.
        let mut loop_ids = vec![100, 101];
        for _ in 0..8 {
            loop_ids.extend_from_slice(&[3, 4, 5, 6, 7, 8, 9, 10]);
        }
        assert!(stop_on_repetition(&mut loop_ids));
        assert_eq!(loop_ids, vec![100, 101, 3, 4, 5, 6, 7, 8, 9, 10]);
    }

    #[test]
    fn stateful_stream_matches_oneshot_encoder_and_cross_kv() {
        let par: Arc<dyn Parallel> = Arc::new(Serial);
        let mut loader = CpuLoader::new(par.clone());
        let mut rng = Rng::new(1337);

        // Choose enc_d = 12 (not a multiple of 8 -> enc_d_pad = 16) to exercise column padding too.
        let frame_len = 8usize;
        let frame_len_pad = 8usize;
        let enc_d = 12usize;
        let enc_d_pad = 16usize;
        let enc_heads = 2usize;
        let enc_dk = 4usize;
        let enc_attn_d = enc_heads * enc_dk;
        let enc_ffn_d = 24usize;
        let conv2_c_in_pad = 2 * enc_d; // 24 (multiple of 8)
        let dec_d = 8usize;
        let dec_heads = 2usize;
        let dec_dk = 4usize;
        let dec_ffn_d = 16usize;
        let max_pos = 128usize;
        let vocab_n = 16usize;

        fn wf(loader: &mut CpuLoader, rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Weight {
            let v = rng.fill(rows * cols, scale);
            loader.weight_f32(&v, rows, cols).unwrap()
        }
        fn wnorm(loader: &mut CpuLoader, rng: &mut Rng, len: usize) -> Weight {
            let v: Vec<f32> = rng.fill(len, 0.2).into_iter().map(|x| 1.0 + x).collect();
            loader.weight_f32(&v, 1, len).unwrap()
        }

        let zero_enc = loader.weight_f32(&vec![0.0f32; enc_d], 1, enc_d).unwrap();
        let zero_dec = loader.weight_f32(&vec![0.0f32; dec_d], 1, dec_d).unwrap();
        let embed_linear_w = wf(&mut loader, &mut rng, enc_d, frame_len_pad, 0.25);
        let conv1_w = wf(&mut loader, &mut rng, 2 * enc_d, 5 * enc_d_pad, 0.12);
        let conv1_b = wf(&mut loader, &mut rng, 1, 2 * enc_d, 0.05);
        let conv2_w = wf(&mut loader, &mut rng, enc_d, 5 * conv2_c_in_pad, 0.12);
        let conv2_b = wf(&mut loader, &mut rng, 1, enc_d, 0.05);

        let windows = [(4usize, 2usize), (4, 0), (5, 3)];
        let mut enc_layers = Vec::new();
        for &(left_window, right_window) in &windows {
            enc_layers.push(EncLayer {
                norm_attn: wnorm(&mut loader, &mut rng, enc_d),
                qkv: wf(&mut loader, &mut rng, 3 * enc_attn_d, enc_d_pad, 0.2),
                out: wf(&mut loader, &mut rng, enc_d, enc_attn_d, 0.2),
                norm_ffn: wnorm(&mut loader, &mut rng, enc_d),
                fc1: wf(&mut loader, &mut rng, enc_ffn_d, enc_d_pad, 0.15),
                fc1_b: wf(&mut loader, &mut rng, 1, enc_ffn_d, 0.05),
                fc2: wf(&mut loader, &mut rng, enc_d, enc_ffn_d, 0.15),
                fc2_b: wf(&mut loader, &mut rng, 1, enc_d, 0.05),
                left_window,
                right_window,
            });
        }
        let enc_final_norm = wnorm(&mut loader, &mut rng, enc_d);
        let adapter_pos_emb = HostRows::from_f32(&rng.fill(max_pos * enc_d, 0.1), enc_d);
        let adapter_proj = Some(wf(&mut loader, &mut rng, dec_d, enc_d_pad, 0.2));
        let dec_embed_rows = HostRows::from_f32(&rng.fill(vocab_n * dec_d, 0.2), dec_d);
        let dec_lm_head = wf(&mut loader, &mut rng, vocab_n, dec_d, 0.2);
        let dec_layers = vec![DecLayer {
            norm_self: wnorm(&mut loader, &mut rng, dec_d),
            self_q: wf(&mut loader, &mut rng, dec_d, dec_d, 0.2),
            self_kv: wf(&mut loader, &mut rng, 2 * dec_d, dec_d, 0.2),
            self_out: wf(&mut loader, &mut rng, dec_d, dec_d, 0.2),
            norm_cross: wnorm(&mut loader, &mut rng, dec_d),
            cross_q: wf(&mut loader, &mut rng, dec_d, dec_d, 0.2),
            cross_kv: wf(&mut loader, &mut rng, 2 * dec_d, dec_d, 0.2),
            cross_out: wf(&mut loader, &mut rng, dec_d, dec_d, 0.2),
            norm_ffn: wnorm(&mut loader, &mut rng, dec_d),
            ff_up: wf(&mut loader, &mut rng, 2 * dec_ffn_d, dec_d, 0.2),
            ff_up_b: wf(&mut loader, &mut rng, 1, 2 * dec_ffn_d, 0.05),
            ff_down: wf(&mut loader, &mut rng, dec_d, dec_ffn_d, 0.2),
            ff_down_b: wf(&mut loader, &mut rng, 1, dec_d, 0.05),
        }];
        let dec_final_norm = wnorm(&mut loader, &mut rng, dec_d);

        let m = MoonshineStreaming {
            sample_rate: 16_000,
            enc_d,
            enc_d_pad,
            enc_heads,
            enc_dk,
            enc_attn_d,
            enc_ffn_d,
            frame_len,
            frame_len_pad,
            conv2_c_in_pad,
            cmvn_eps: 1e-6,
            comp_k: 0.75,
            dec_d,
            dec_heads,
            dec_dk,
            dec_ffn_d,
            rotary_dim: 2,
            rope_theta: 10_000.0,
            max_pos,
            vocab_n,
            bos: 1,
            eos: 2,
            zero_enc,
            zero_dec,
            embed_linear_w,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            enc_layers,
            enc_final_norm,
            adapter_pos_emb,
            adapter_proj,
            dec_embed_rows,
            dec_lm_head,
            dec_layers,
            dec_final_norm,
            vocab: (0..vocab_n).map(|i| format!("t{}", i)).collect(),
        };

        let mut ops = CpuOps::new(loader.finish(), &PORTABLE, par.clone());

        // Non-multiple of spf (= 32 samples) so the final flush exercises partial-frame right padding too.
        let pcm = rng.fill(32 * 45 + 13, 0.8);
        let t_total = encoder_t_enc(pcm.len(), frame_len);
        assert_eq!(t_total, 46);

        // One-shot offline cross-KV ground truth.
        let plan = m.plan(&mut ops, t_total, t_total, 32).unwrap();
        let mut fe = Vec::new();
        let mut pos = Vec::new();
        let tf = m.frontend_frames(&pcm, &mut fe, par.as_ref());
        m.fill_pos_emb(0, t_total, &mut pos);
        ops.write(plan.pos_buf, &pos[..t_total * enc_d]).unwrap();
        ops.upload(plan.frames, &fe[..tf * frame_len_pad]).unwrap();
        let t_enc = m.queue_encode_window(&mut ops, &plan, tf);
        assert_eq!(t_enc, t_total);
        m.queue_adapt_and_cross(&mut ops, &plan, 0, 0, t_enc);
        let mut want = vec![0.0f32; t_total * 2 * dec_d];
        ops.read(plan.cross[0], &mut want).unwrap();
        ops.arena_free(plan.arena);

        // Stateful incremental streaming across varied chunk sizes (including tiny 1-frame and 7-frame steps).
        let spf = m.samples_per_enc_frame();
        for &chunk_frames in &[1usize, 3, 7, 16] {
            let mut splan = m.stream_plan(&mut ops, chunk_frames.max(8), t_total, 32).unwrap();
            let mut t_emitted = 0usize;
            let mut off = 0usize;
            while pcm.len() - off >= spf {
                let take_f = ((pcm.len() - off) / spf).min(chunk_frames);
                let slice = &pcm[off..off + take_f * spf];
                off += take_f * spf;
                let pred = m.predict_stream_emit(&splan, take_f, false);
                let tf_c = m.frontend_frames(slice, &mut fe, par.as_ref());
                if pred > 0 {
                    m.fill_pos_emb(t_emitted, pred, &mut pos);
                    ops.write(splan.pos_buf, &pos[..pred * enc_d]).unwrap();
                }
                ops.upload(splan.frames, &fe[..tf_c * frame_len_pad]).unwrap();
                let got_n = m.queue_stream_step(&mut ops, &mut splan, tf_c, t_emitted, false).unwrap();
                assert_eq!(got_n, pred, "predict_stream_emit mismatch for chunk_frames={}", chunk_frames);
                t_emitted += got_n;
            }
            // Final flush with trailing partial PCM (< spf).
            let tail = &pcm[off..];
            let tail_f = if tail.is_empty() { 0 } else { encoder_t_enc(tail.len(), frame_len) };
            let pred = m.predict_stream_emit(&splan, tail_f, true);
            let tf_c = if tail.is_empty() { 0 } else { m.frontend_frames(tail, &mut fe, par.as_ref()) };
            if pred > 0 {
                m.fill_pos_emb(t_emitted, pred, &mut pos);
                ops.write(splan.pos_buf, &pos[..pred * enc_d]).unwrap();
            }
            if tf_c > 0 {
                ops.upload(splan.frames, &fe[..tf_c * frame_len_pad]).unwrap();
            }
            let got_n = m.queue_stream_step(&mut ops, &mut splan, tf_c, t_emitted, true).unwrap();
            assert_eq!(got_n, pred);
            t_emitted += got_n;
            assert_eq!(t_emitted, t_total);

            let mut got = vec![0.0f32; t_total * 2 * dec_d];
            ops.read(splan.cross[0], &mut got).unwrap();
            let err = crate::selftest::rel_err(&want, &got);
            assert!(err < 1e-5, "stateful stream cross-KV mismatch for chunk_frames={}: rel_err={}", chunk_frames, err);

            // Reset and verify reuse starts cleanly from zeroed state.
            m.reset_stream_state(&mut ops, &mut splan).unwrap();
            assert!(splan.layers.iter().all(|st| st.kv_len == 0 && st.pending_len == 0));
            ops.arena_free(splan.arena);
        }
    }
}
