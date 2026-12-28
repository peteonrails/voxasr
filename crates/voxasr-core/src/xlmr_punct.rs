//! XLM-RoBERTa multilingual punctuation restoration and true-casing.
//!
//! Runs `1-800-BAD-CODE/xlm-roberta_punctuation_fullstop_truecase` converted
//! to a self-contained GGUF (`general.architecture = "xlmr_punct"`), including
//! its SentencePiece Unigram vocabulary and scores.
//!
//! The 12-layer RoBERTa encoder runs through [`Ops`] (CPU SIMD or Vulkan GPU),
//! while the large 250k-entry word embedding table stays on the host in its
//! compact quantized representation (Q8_0 / F16 / F32) so only the `T <= 256`
//! rows needed for a chunk are dequantized per call.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use crate::conformer::Norm;
use crate::gguf::{self, Gguf, TensorSource, Value, TYPE_F16, TYPE_F32, TYPE_Q8_0};
use crate::load;
use crate::ops::{Act, EngineError, Ops, Weight, WeightSink};

pub const MAX_LENGTH: usize = 256;

pub const PRE_LABELS: [&str; 2] = ["", "¿"];
pub const POST_LABELS: [&str; 17] = [
    "",
    "<ACRONYM>",
    ".",
    ",",
    "?",
    "？",
    "，",
    "。",
    "、",
    "・",
    "।",
    "؟",
    "،",
    ";",
    "።",
    "፣",
    "፧",
];

/// Compact host-side word embedding table so we don't upload 250k rows to VRAM.
enum WordEmb {
    Q8_0 { data: Vec<u8>, cols: usize },
    F16 { data: Vec<u16>, cols: usize },
    F32 { data: Vec<f32>, cols: usize },
    Other { data: Vec<u8>, dtype: u32, cols: usize },
}

impl WordEmb {
    fn load(g: &Gguf, src: &dyn TensorSource, name: &str, vocab: usize, cols: usize) -> Result<Self, String> {
        let dims = [cols as u64, vocab as u64];
        let idx = g.expect(name, &dims)?;
        match g.tensors[idx].dtype {
            TYPE_Q8_0 => {
                if cols % 32 != 0 {
                    return Err(format!("{}: Q8_0 requires cols % 32 == 0, got {}", name, cols));
                }
                let data = g.tensor_vec(src, idx)?;
                Ok(Self::Q8_0 { data, cols })
            }
            TYPE_F16 => {
                let bytes = g.tensor_vec(src, idx)?;
                let data = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b))
                    .collect();
                Ok(Self::F16 { data, cols })
            }
            TYPE_F32 => {
                let data = gguf::to_f32(g, src, idx)?;
                Ok(Self::F32 { data, cols })
            }
            other => {
                let (qk, _) = gguf::block_info(other).ok_or_else(|| format!("{}: unsupported embedding dtype {}", name, other))?;
                if cols % qk == 0 {
                    let data = g.tensor_vec(src, idx)?;
                    Ok(Self::Other { data, dtype: other, cols })
                } else {
                    let data = gguf::to_f32(g, src, idx)?;
                    Ok(Self::F32 { data, cols })
                }
            }
        }
    }

    fn add_row(&self, row: usize, dst: &mut [f32]) {
        match self {
            Self::Q8_0 { data, cols } => {
                let blocks_per_row = cols / 32;
                let row_off = row * blocks_per_row * 34;
                for blk in 0..blocks_per_row {
                    let b = row_off + blk * 34;
                    let d = gguf::f16_to_f32((data[b] as u16) | ((data[b + 1] as u16) << 8));
                    let out = &mut dst[blk * 32..(blk + 1) * 32];
                    for i in 0..32 {
                        out[i] += d * ((data[b + 2 + i] as i8) as f32);
                    }
                }
            }
            Self::F16 { data, cols } => {
                let row_slice = &data[row * cols..(row + 1) * cols];
                for (o, &h) in dst.iter_mut().zip(row_slice.iter()) {
                    *o += gguf::f16_to_f32(h);
                }
            }
            Self::F32 { data, cols } => {
                let row_slice = &data[row * cols..(row + 1) * cols];
                for (o, &v) in dst.iter_mut().zip(row_slice.iter()) {
                    *o += v;
                }
            }
            Self::Other { data, dtype, cols } => {
                let (qk, bs) = gguf::block_info(*dtype).expect("WordEmb validated dtype");
                let row_bytes = (*cols / qk) * bs;
                let mut tmp = vec![0.0f32; *cols];
                gguf::dequant_slice(*dtype, &data[row * row_bytes..(row + 1) * row_bytes], &mut tmp)
                    .expect("WordEmb validated row shape");
                for (o, &v) in dst.iter_mut().zip(tmp.iter()) {
                    *o += v;
                }
            }
        }
    }
}

/// Pure-Rust SentencePiece Unigram Viterbi tokenizer matching XLM-RoBERTa's
/// `WhitespaceSplit + Metaspace('▁', add_prefix_space=True)` pre-tokenizer.
pub struct UnigramTokenizer {
    tokens: Vec<String>,
    scores: Vec<f32>,
    piece_to_id: HashMap<String, u32>,
    max_piece_bytes: usize,
    unk_penalty: f32,
    pub bos_id: u32,
    pub eos_id: u32,
    pub unk_id: u32,
}

impl UnigramTokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
        let tokens = read_str_array(g, "tokenizer.ggml.tokens")?;
        let scores = read_f32_array(g, "tokenizer.ggml.scores")?;
        if tokens.len() != scores.len() {
            return Err(format!(
                "xlmr_punct: tokens ({}) and scores ({}) length mismatch",
                tokens.len(),
                scores.len()
            ));
        }
        let bos_id = g.get_u64("xlmr.bos_id").unwrap_or(0) as u32;
        let pad_id = g.get_u64("xlmr.pad_id").unwrap_or(1) as u32;
        let eos_id = g.get_u64("xlmr.eos_id").unwrap_or(2) as u32;
        let unk_id = g.get_u64("xlmr.unk_id").unwrap_or(3) as u32;
        let mask_id = tokens.len().saturating_sub(1) as u32;

        let mut piece_to_id = HashMap::with_capacity(tokens.len());
        let mut max_piece_bytes = 0usize;
        let mut min_score = f32::INFINITY;
        for (i, (tok, &sc)) in tokens.iter().zip(scores.iter()).enumerate() {
            let id = i as u32;
            if id == bos_id || id == pad_id || id == eos_id || id == unk_id || (id == mask_id && tok == "<mask>") {
                continue;
            }
            if tok.is_empty() {
                continue;
            }
            if tok.len() > max_piece_bytes {
                max_piece_bytes = tok.len();
            }
            if sc < min_score {
                min_score = sc;
            }
            piece_to_id.entry(tok.clone()).or_insert(id);
        }
        let unk_penalty = if min_score.is_finite() { min_score - 10.0 } else { -25.0 };

        Ok(Self {
            tokens,
            scores,
            piece_to_id,
            max_piece_bytes,
            unk_penalty,
            bos_id,
            eos_id,
            unk_id,
        })
    }

    pub fn token_str(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map(|s| s.as_str()).unwrap_or("<unk>")
    }

    /// Encode text into `(token_ids, token_strings)` WITHOUT `<s>`/`</s>`.
    pub fn encode(&self, text: &str) -> (Vec<u32>, Vec<String>) {
        let mut ids = Vec::new();
        let mut pieces = Vec::new();
        for word in text.split_whitespace() {
            let prefixed = format!("\u{2581}{}", word);
            self.encode_word(&prefixed, &mut ids, &mut pieces);
        }
        (ids, pieces)
    }

    fn encode_word(&self, s: &str, out_ids: &mut Vec<u32>, out_pieces: &mut Vec<String>) {
        let n = s.len();
        if n == 0 {
            return;
        }
        // Collect byte indices of UTF-8 character boundaries.
        let mut bounds: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
        bounds.push(n);
        let m = bounds.len() - 1; // number of chars

        let mut dp = vec![f32::NEG_INFINITY; m + 1];
        let mut back: Vec<(usize, u32)> = vec![(0, self.unk_id); m + 1];
        dp[0] = 0.0;

        for i in 0..m {
            if !dp[i].is_finite() {
                continue;
            }
            let start = bounds[i];
            let mut matched = false;
            for j in (i + 1)..=m {
                let end = bounds[j];
                if end - start > self.max_piece_bytes {
                    break;
                }
                let slice = &s[start..end];
                if let Some(&id) = self.piece_to_id.get(slice) {
                    matched = true;
                    let cand = dp[i] + self.scores[id as usize];
                    if cand > dp[j] {
                        dp[j] = cand;
                        back[j] = (i, id);
                    }
                }
            }
            if !matched {
                // Single-character UNK fallback.
                let cand = dp[i] + self.unk_penalty;
                if cand > dp[i + 1] {
                    dp[i + 1] = cand;
                    back[i + 1] = (i, self.unk_id);
                }
            }
        }

        // Backtrack and merge consecutive UNKs.
        let mut rev: Vec<(usize, usize, u32)> = Vec::new();
        let mut cur = m;
        while cur > 0 {
            let (prev, id) = back[cur];
            rev.push((bounds[prev], bounds[cur], id));
            cur = prev;
        }
        rev.reverse();

        for (start, end, id) in rev {
            if id == self.unk_id && out_ids.last() == Some(&self.unk_id) {
                if let Some(last_piece) = out_pieces.last_mut() {
                    last_piece.push_str(&s[start..end]);
                }
                continue;
            }
            out_ids.push(id);
            if id == self.unk_id {
                out_pieces.push(s[start..end].to_string());
            } else {
                out_pieces.push(self.tokens[id as usize].clone());
            }
        }
    }
}

struct EncoderLayer {
    attn_qkv: Weight,
    attn_qkv_b: Weight,
    attn_out: Weight,
    attn_out_b: Weight,
    attn_ln: Norm,
    ffn_up: Weight,
    ffn_up_b: Weight,
    ffn_down: Weight,
    ffn_down_b: Weight,
    ffn_ln: Norm,
}

struct MlpHead {
    w0: Vec<f32>, // [hidden, in_dim]
    b0: Vec<f32>, // [hidden]
    w1: Vec<f32>, // [out_dim, hidden]
    b1: Vec<f32>, // [out_dim]
    in_dim: usize,
    hidden: usize,
    out_dim: usize,
}

impl MlpHead {
    fn load(
        g: &Gguf,
        src: &dyn TensorSource,
        prefix: &str,
        in_dim: usize,
        hidden: usize,
        out_dim: usize,
    ) -> Result<Self, String> {
        let w0 = load::host(g, src, &format!("{}.0.weight", prefix), &[in_dim as u64, hidden as u64])?;
        let b0 = load::host(g, src, &format!("{}.0.bias", prefix), &[hidden as u64])?;
        let w1 = load::host(g, src, &format!("{}.1.weight", prefix), &[hidden as u64, out_dim as u64])?;
        let b1 = load::host(g, src, &format!("{}.1.bias", prefix), &[out_dim as u64])?;
        Ok(Self { w0, b0, w1, b1, in_dim, hidden, out_dim })
    }

    /// Run `Linear(ReLU(Linear(x)))` for a single token vector `x` of length `in_dim`.
    fn forward_row(&self, x: &[f32], scratch: &mut [f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(scratch.len(), self.hidden);
        debug_assert_eq!(out.len(), self.out_dim);
        for h in 0..self.hidden {
            let row = &self.w0[h * self.in_dim..(h + 1) * self.in_dim];
            let mut acc = self.b0[h];
            for (&a, &b) in x.iter().zip(row.iter()) {
                acc += a * b;
            }
            scratch[h] = if acc > 0.0 { acc } else { 0.0 };
        }
        for o in 0..self.out_dim {
            let row = &self.w1[o * self.hidden..(o + 1) * self.hidden];
            let mut acc = self.b1[o];
            for (&a, &b) in scratch.iter().zip(row.iter()) {
                acc += a * b;
            }
            out[o] = acc;
        }
    }
}

/// Raw per-token predictions produced by [`XlmrPunctModel::predict_ids`].
#[derive(Debug, Clone)]
pub struct ChunkPredictions {
    pub pre: Vec<usize>,
    pub post: Vec<usize>,
    pub cap: Vec<[bool; 16]>,
    pub seg: Vec<bool>,
}

/// Loaded XLM-RoBERTa punctuation and true-casing model.
pub struct XlmrPunctModel {
    pub tokenizer: UnigramTokenizer,
    vocab_size: usize,
    hidden_size: usize,
    num_heads: usize,
    intermediate_size: usize,
    max_pos: usize,
    pos_offset: usize,
    ln_eps: f32,
    seg_threshold: f32,
    word_emb: WordEmb,
    pos_emb: Vec<f32>, // [max_pos, hidden_size] with token_type_embeddings[0] folded in
    emb_ln: Norm,
    layers: Vec<EncoderLayer>,
    head_post: MlpHead,
    head_pre: MlpHead,
    head_seg: MlpHead,
    head_cap: MlpHead,
    punct_emb: Vec<f32>, // [17, 4]
}

impl XlmrPunctModel {
    pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Self, String> {
        let arch = g.get_str("general.architecture").unwrap_or("");
        if arch != "xlmr_punct" {
            return Err(format!("expected general.architecture=xlmr_punct, got {:?}", arch));
        }

        let vocab_size = load::key_usize(g, "xlmr.vocab_size")?;
        let hidden_size = load::key_usize(g, "xlmr.hidden_size")?;
        let num_layers = load::key_usize(g, "xlmr.num_layers")?;
        let num_heads = load::key_usize(g, "xlmr.num_heads")?;
        let intermediate_size = load::key_usize(g, "xlmr.intermediate_size")?;
        let max_pos = load::key_usize(g, "xlmr.max_position_embeddings")?;
        let pos_offset = g.get_u64("xlmr.pos_offset").unwrap_or(2) as usize;
        let ln_eps = g.get_f64("xlmr.layer_norm_eps").unwrap_or(1e-5) as f32;
        let seg_threshold = g.get_f64("xlmr.seg_threshold").unwrap_or(0.05) as f32;

        if hidden_size == 0 || num_heads == 0 || hidden_size % num_heads != 0 {
            return Err(format!(
                "xlmr_punct: invalid hidden_size={} num_heads={}",
                hidden_size, num_heads
            ));
        }

        let tokenizer = UnigramTokenizer::from_gguf(g)?;
        let word_emb = WordEmb::load(g, src, "emb.word.weight", vocab_size, hidden_size)?;
        let pos_emb = load::host(g, src, "emb.pos.weight", &[hidden_size as u64, max_pos as u64])?;
        let emb_ln = load::norm(g, src, ops, "emb.ln", hidden_size)?;

        let d = hidden_size;
        let d3 = 3 * d;
        let d_ff = intermediate_size;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("blk.{}", i);
            layers.push(EncoderLayer {
                attn_qkv: load::mat(g, src, ops, &format!("{}.attn_qkv.weight", p), &[d as u64, d3 as u64], d3, d)?,
                attn_qkv_b: load::vecw(g, src, ops, &format!("{}.attn_qkv.bias", p), d3)?,
                attn_out: load::mat(g, src, ops, &format!("{}.attn_out.weight", p), &[d as u64, d as u64], d, d)?,
                attn_out_b: load::vecw(g, src, ops, &format!("{}.attn_out.bias", p), d)?,
                attn_ln: load::norm(g, src, ops, &format!("{}.attn_ln", p), d)?,
                ffn_up: load::mat(g, src, ops, &format!("{}.ffn_up.weight", p), &[d as u64, d_ff as u64], d_ff, d)?,
                ffn_up_b: load::vecw(g, src, ops, &format!("{}.ffn_up.bias", p), d_ff)?,
                ffn_down: load::mat(g, src, ops, &format!("{}.ffn_down.weight", p), &[d_ff as u64, d as u64], d, d_ff)?,
                ffn_down_b: load::vecw(g, src, ops, &format!("{}.ffn_down.bias", p), d)?,
                ffn_ln: load::norm(g, src, ops, &format!("{}.ffn_ln", p), d)?,
            });
        }

        let head_post = MlpHead::load(g, src, "head.post", d, 256, 17)?;
        let head_pre = MlpHead::load(g, src, "head.pre", d, 256, 2)?;
        let head_seg = MlpHead::load(g, src, "head.seg", d + 4, 128, 2)?;
        let head_cap = MlpHead::load(g, src, "head.cap", d + 1, 128, 16)?;
        let punct_emb = load::host(g, src, "head.punct_emb.weight", &[4, 17])?;

        Ok(Self {
            tokenizer,
            vocab_size,
            hidden_size,
            num_heads,
            intermediate_size,
            max_pos,
            pos_offset,
            ln_eps,
            seg_threshold,
            word_emb,
            pos_emb,
            emb_ln,
            layers,
            head_post,
            head_pre,
            head_seg,
            head_cap,
            punct_emb,
        })
    }

    /// Run encoder + 4 decoder heads on a token ID sequence (including `<s>` and `</s>`).
    pub fn predict_ids(&self, ops: &mut dyn Ops, ids: &[u32]) -> Result<ChunkPredictions, EngineError> {
        let t = ids.len();
        if t == 0 {
            return Ok(ChunkPredictions {
                pre: Vec::new(),
                post: Vec::new(),
                cap: Vec::new(),
                seg: Vec::new(),
            });
        }
        if t + self.pos_offset > self.max_pos {
            return Err(EngineError::Failed(format!(
                "xlmr_punct: sequence length {} exceeds max_pos - pos_offset ({})",
                t,
                self.max_pos - self.pos_offset
            )));
        }

        let d = self.hidden_size;
        let dk = d / self.num_heads;
        let mut emb_host = vec![0.0f32; t * d];
        for (pos, &id) in ids.iter().enumerate() {
            let row_id = if (id as usize) < self.vocab_size {
                id as usize
            } else {
                self.tokenizer.unk_id as usize
            };
            let dst = &mut emb_host[pos * d..(pos + 1) * d];
            let p_idx = pos + self.pos_offset;
            dst.copy_from_slice(&self.pos_emb[p_idx * d..(p_idx + 1) * d]);
            self.word_emb.add_row(row_id, dst);
        }

        let arena = ops.arena_create();
        let res = (|| -> Result<Vec<f32>, EngineError> {
            let buf_a = ops.buffer(arena, t * d)?;
            let buf_b = ops.buffer(arena, t * d)?;
            let qkv_buf = ops.buffer(arena, t * 3 * d)?;
            let attn_out = ops.buffer(arena, t * d)?;
            let ff_buf = ops.buffer(arena, t * self.intermediate_size)?;

            ops.upload(buf_a, &emb_host)?;
            ops.layer_norm(buf_a, buf_b, t, d, &self.emb_ln.gamma, &self.emb_ln.beta, self.ln_eps);

            // `x` starts in `buf_b`. Each layer leaves its output in `buf_b`.
            let x = buf_b;
            let mid = buf_a;
            for l in &self.layers {
                ops.matmul(x, &l.attn_qkv, Some(&l.attn_qkv_b), qkv_buf, t, Act::None, 0.0);
                ops.attention(qkv_buf, attn_out, t, self.num_heads, dk, None);
                ops.matmul(attn_out, &l.attn_out, Some(&l.attn_out_b), x, t, Act::None, 1.0);
                ops.layer_norm(x, mid, t, d, &l.attn_ln.gamma, &l.attn_ln.beta, self.ln_eps);
                ops.matmul(mid, &l.ffn_up, Some(&l.ffn_up_b), ff_buf, t, Act::Gelu, 0.0);
                ops.matmul(ff_buf, &l.ffn_down, Some(&l.ffn_down_b), mid, t, Act::None, 1.0);
                ops.layer_norm(mid, x, t, d, &l.ffn_ln.gamma, &l.ffn_ln.beta, self.ln_eps);
            }

            let mut hidden = vec![0.0f32; t * d];
            ops.read(x, &mut hidden)?;
            Ok(hidden)
        })();
        ops.arena_free(arena);
        let hidden = res?;

        let mut pre = Vec::with_capacity(t);
        let mut post = Vec::with_capacity(t);
        let mut seg = Vec::with_capacity(t);
        let mut seg_argmax = Vec::with_capacity(t);
        let mut cap = Vec::with_capacity(t);

        let mut scratch_256 = vec![0.0f32; 256];
        let mut scratch_128 = vec![0.0f32; 128];
        let mut post_logits = [0.0f32; 17];
        let mut pre_logits = [0.0f32; 2];
        let mut seg_logits = [0.0f32; 2];
        let mut cap_logits = [0.0f32; 16];
        let mut seg_in = vec![0.0f32; d + 4];
        let mut cap_in = vec![0.0f32; d + 1];

        for pos in 0..t {
            let h = &hidden[pos * d..(pos + 1) * d];

            self.head_post.forward_row(h, &mut scratch_256, &mut post_logits);
            let post_id = argmax_slice(&post_logits);
            post.push(post_id);

            self.head_pre.forward_row(h, &mut scratch_256, &mut pre_logits);
            pre.push(argmax_slice(&pre_logits));

            seg_in[..d].copy_from_slice(h);
            seg_in[d..].copy_from_slice(&self.punct_emb[post_id * 4..(post_id + 1) * 4]);
            self.head_seg.forward_row(&seg_in, &mut scratch_128, &mut seg_logits);
            let max_s = seg_logits[0].max(seg_logits[1]);
            let e0 = (seg_logits[0] - max_s).exp();
            let e1 = (seg_logits[1] - max_s).exp();
            let p1 = e1 / (e0 + e1);
            seg.push(p1 > self.seg_threshold);
            seg_argmax.push(if seg_logits[1] > seg_logits[0] { 1u8 } else { 0u8 });
        }

        // The checkpoint forces seg_argmax[0] = 1 (BOS starts a sentence) and
        // shifts right by 1 before feeding into the true-casing head.
        if !seg_argmax.is_empty() {
            seg_argmax[0] = 1;
        }
        for pos in 0..t {
            let h = &hidden[pos * d..(pos + 1) * d];
            cap_in[..d].copy_from_slice(h);
            cap_in[d] = if pos == 0 { 0.0 } else { seg_argmax[pos - 1] as f32 };
            self.head_cap.forward_row(&cap_in, &mut scratch_128, &mut cap_logits);
            let mut flags = [false; 16];
            for c in 0..16 {
                // sigmoid(x) > 0.5 <=> x > 0.0
                flags[c] = cap_logits[c] > 0.0;
            }
            cap.push(flags);
        }

        Ok(ChunkPredictions { pre, post, cap, seg })
    }

    /// Restore punctuation and true-casing on plain (lowercase) ASR text.
    pub fn restore(&self, ops: &mut dyn Ops, text: &str) -> Result<String, EngineError> {
        if text.trim().is_empty() {
            return Ok(text.to_string());
        }
        let input = text.trim().to_lowercase();
        let (ids, tokens) = self.tokenizer.encode(&input);
        if ids.is_empty() {
            return Ok(text.to_string());
        }

        let mut restored = Vec::new();
        let chunk_max = MAX_LENGTH - 2;
        for start in (0..ids.len()).step_by(chunk_max) {
            let end = (start + chunk_max).min(ids.len());
            let mut chunk_ids = Vec::with_capacity(end - start + 2);
            chunk_ids.push(self.tokenizer.bos_id);
            chunk_ids.extend_from_slice(&ids[start..end]);
            chunk_ids.push(self.tokenizer.eos_id);
            let preds = self.predict_ids(ops, &chunk_ids)?;
            let n = end - start;
            restored.push(apply_predictions(
                &tokens[start..end],
                &preds.pre[1..1 + n],
                &preds.post[1..1 + n],
                &preds.cap[1..1 + n],
                &preds.seg[1..1 + n],
            ));
        }
        Ok(restored.join(" "))
    }
}

pub fn apply_predictions(
    tokens: &[String],
    pre: &[usize],
    post: &[usize],
    cap: &[[bool; 16]],
    boundaries: &[bool],
) -> String {
    let mut out = String::new();
    for (idx, token) in tokens.iter().enumerate() {
        let leading_space = token.starts_with('\u{2581}') && !out.is_empty() && !out.ends_with(' ');
        if leading_space {
            out.push(' ');
        }
        let pre_label = PRE_LABELS.get(pre[idx]).copied().unwrap_or("");
        out.push_str(pre_label);

        let post_label = POST_LABELS.get(post[idx]).copied().unwrap_or("");
        // The true-case head scores every character of the token, the `▁`
        // word marker included, so a stripped piece's flags start at 1.
        let (piece, first_flag) = match token.strip_prefix('\u{2581}') {
            Some(piece) => (piece, 1usize),
            None => (token.as_str(), 0usize),
        };
        for (char_idx, ch) in piece.chars().enumerate() {
            let flag = first_flag + char_idx;
            if flag < 16 && cap[idx][flag] {
                out.extend(ch.to_uppercase());
            } else {
                out.push(ch);
            }
            if post_label == "<ACRONYM>" {
                out.push('.');
            }
        }
        if post_label != "<ACRONYM>" {
            out.push_str(post_label);
        }
        if boundaries[idx] && idx + 1 < tokens.len() && !out.ends_with(' ') {
            out.push(' ');
        }
    }
    out.trim().to_string()
}

fn argmax_slice(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

fn read_str_array(g: &Gguf, key: &str) -> Result<Vec<String>, String> {
    let Some(Value::Arr(items)) = g.get(key) else {
        return Err(format!("gguf: missing string array {}", key));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::Str(s) => out.push(s.clone()),
            _ => return Err(format!("gguf: {} contains non-string element", key)),
        }
    }
    Ok(out)
}

fn read_f32_array(g: &Gguf, key: &str) -> Result<Vec<f32>, String> {
    let Some(Value::Arr(items)) = g.get(key) else {
        return Err(format!("gguf: missing f32 array {}", key));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::Float(f) => out.push(*f as f32),
            _ => return Err(format!("gguf: {} contains non-float element", key)),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::cpu::{CpuLoader, CpuOps};
    use crate::gguf::FileSource;
    use crate::kernels::PORTABLE;
    use crate::par::Serial;

    #[test]
    fn apply_predictions_cases_and_punctuates() {
        let tokens = vec![
            "\u{2581}hello".to_string(),
            "\u{2581}dana".to_string(),
            "\u{2581}by".to_string(),
            "\u{2581}fri".to_string(),
            "day".to_string(),
        ];
        let mut caps = vec![[false; 16]; 5];
        caps[0][0] = true; // noise on ▁
        caps[0][1] = true; // H
        caps[1][1] = true; // D
        caps[3][1] = true; // F
        let out = apply_predictions(&tokens, &[0; 5], &[3, 3, 0, 0, 4], &caps, &[false; 5]);
        assert_eq!(out, "Hello, Dana, by Friday?");
    }

    #[test]
    fn apply_predictions_continuation_and_acronym() {
        let tokens = vec!["\u{2581}i".to_string(), "phone".to_string(), "\u{2581}pm".to_string()];
        let mut caps = vec![[false; 16]; 3];
        caps[1][0] = true; // P in continuation piece
        let out = apply_predictions(&tokens, &[0, 0, 0], &[0, 0, 1], &caps, &[false, false, true]);
        assert_eq!(out, "iPhone p.m.");
    }

    #[test]
    fn xlmr_punct_gguf_restores_demo_sentences() {
        let Ok(path) = std::env::var("VOXASR_TEST_XLMR_PUNCT_GGUF") else {
            return;
        };
        let src = FileSource::open(&path).expect("open xlmr gguf");
        let head_len = (src.len() as usize).min(16 * 1024 * 1024);
        let mut head = vec![0u8; head_len];
        src.read_at(0, &mut head).expect("read header");
        let g = gguf::parse_header(&head, src.len() as usize).expect("parse xlmr gguf");
        let par: Arc<dyn crate::par::Parallel> = Arc::new(Serial);
        let mut loader = CpuLoader::new(par.clone());
        let model = XlmrPunctModel::load(&g, &src, &mut loader).expect("load xlmr");
        let mut ops = CpuOps::new(loader.finish(), &PORTABLE, par);

        for (input, expected) in [
            (
                "hello dana can you send me the release notes by friday i want to read them before the meeting on monday",
                "Hello, Dana, can you send me the release notes by Friday? I want to read them before the meeting on Monday.",
            ),
            (
                "remind me to send the release notes to the team on friday afternoon",
                "Remind me to send the release notes to the team on Friday afternoon.",
            ),
        ] {
            let got = model.restore(&mut ops, input).expect("restore");
            println!("IN:  {}\nOUT: {}", input, got);
            assert_eq!(got, expected, "input: {}", input);
        }
    }
}
