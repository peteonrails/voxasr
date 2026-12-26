//! Mistral Voxtral Mini (`general.architecture = voxtral`): Whisper-large-v3
//! 128-mel audio encoder, 2-layer GELU multimodal projector (4x frame stacking),
//! and Ministral 3B GQA Transformer decoder (RMSNorm, NeoX RoPE, SwiGLU) with
//! Tekken BPE detokenization.
//!
//! ```text
//! per 30s chunk (3000 mel frames):
//!   encoder:   x = gelu(conv1(mel)); x = gelu(conv2_stride2(x)) + P_enc
//!              per layer: x += Attn(LN x); x += W2 gelu(W1 LN x)
//!              h = LN_post x                             [1500][1280]
//!   projector: audio = W_p2 gelu(W_p1 reshape(h, [375][5120]))  [375][3072]
//!
//! prompt:  [BOS, INST, BEGIN_AUDIO, <audio_embeds>, END_INST, (lang:xx), TRANSCRIBE]
//! decoder: per layer:
//!            x += O(GQA(RoPE(Q(RMS x)), RoPE(K(RMS x)), V(RMS x)))  (KV cached)
//!            x += W_down SwiGLU([W_gate; W_up] RMS x)
//!          logits = lm_head . RMS_final x
//! ```

use crate::cohere::HostRows;
use crate::conformer::Norm;
use crate::gguf::{Gguf, TensorSource};
use crate::load::{host, key_usize, mat, mat_from, norm, vecw};
use crate::ops::{Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};
use crate::par::Parallel;
use crate::whisper_mel::{self, Mel, Tables};

const ENC_EPS: f32 = 1e-5;
/// Rows processed per prefill chunk so decoder activation buffers stay small.
pub const PREFILL_CHUNK: usize = 128;
/// Maximum KV-cache length supported by the Vulkan GQA kernel (`MHA_MAX_KEYS`).
pub const MAX_DECODE_SEQ: usize = 4096;

pub struct EncLayer {
    pub ln_attn: Norm,
    pub qkv: Weight,
    pub qkv_b: Weight,
    pub out: Weight,
    pub out_b: Weight,
    pub ln_mlp: Norm,
    pub ff_in: Weight,
    pub ff_in_b: Weight,
    pub ff_out: Weight,
    pub ff_out_b: Weight,
}

pub struct DecLayer {
    pub norm_self: Weight,
    pub self_q: Weight,
    pub self_k: Weight,
    pub self_v: Weight,
    pub self_out: Weight,
    pub norm_ff: Weight,
    pub ff_gate_up: Weight,
    pub ff_down: Weight,
}

pub struct Voxtral {
    pub sample_rate: usize,
    pub n_mels: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub chunk_length_s: usize,
    pub filters: Vec<f32>,

    pub enc_d: usize,
    pub enc_heads: usize,
    pub enc_dk: usize,
    pub enc_d_ff: usize,
    pub max_source_positions: usize,
    pub downsample_factor: usize,
    pub conv1: Weight,
    pub conv1_b: Weight,
    pub conv2: Weight,
    pub conv2_b: Weight,
    pub enc_pos: Vec<f32>,
    pub enc_layers: Vec<EncLayer>,
    pub enc_norm: Norm,

    pub proj_l1: Weight,
    pub proj_l2: Weight,

    pub d: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dk: usize,
    pub d_ff: usize,
    pub dec_eps: f32,
    pub rope_theta: f64,
    pub vocab_n: usize,
    pub max_seq: usize,
    pub embed_rows: HostRows,
    pub dec_layers: Vec<DecLayer>,
    pub dec_norm: Weight,
    pub lm_head: Weight,

    pub bos: usize,
    pub eos: usize,
    pub inst: usize,
    pub end_inst: usize,
    pub pad: usize,
    pub audio_tok: usize,
    pub begin_audio: usize,
    pub transcribe: usize,
    pub num_special: usize,
    pub lang_prefix: Vec<usize>,
    pub languages: Vec<(String, usize)>,
    pub vocab: Vec<String>,
}

pub struct Plan {
    pub arena: ArenaId,
    pub cap_chunks: usize,
    pub cap_seq: usize,
    pub cap_rows: usize,

    // Audio encoder buffers (reused per 30s chunk).
    pub col1: Buf,
    pub c1: Buf,
    pub col2: Buf,
    pub enc_x: Buf,
    pub enc_h: Buf,
    pub enc_qkv: Buf,
    pub enc_att: Buf,
    pub enc_ff: Buf,
    pub enc_pos: Buf,

    // Projector + accumulated audio embeddings across chunks.
    pub proj_h: Buf,
    pub audio_embeds: Buf,

    // Decoder KV caches, RoPE table, and chunked activations.
    pub self_k: Vec<Buf>,
    pub self_v: Vec<Buf>,
    pub dec_rope: Buf,
    pub dec_x: Buf,
    pub dec_h: Buf,
    pub dec_q: Buf,
    pub dec_k_tmp: Buf,
    pub dec_att: Buf,
    pub dec_ff_big: Buf,
    pub dec_ff: Buf,
    pub logits: Buf,
}

fn mat2d(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, rows: usize, cols: usize) -> Result<Weight, String> {
    mat(g, src, ops, name, &[cols as u64, rows as u64], rows, cols)
}

fn stacked_pair(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, a: &str, b: &str, rows_each: usize, cols: usize) -> Result<Weight, String> {
    let ia = g.expect(a, &[cols as u64, rows_each as u64])?;
    let ib = g.expect(b, &[cols as u64, rows_each as u64])?;
    mat_from(g, src, ops, a, &[ia, ib], 2 * rows_each, cols)
}

fn stacked_triple(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, a: &str, b: &str, c: &str, rows_each: usize, cols: usize) -> Result<Weight, String> {
    let ia = g.expect(a, &[cols as u64, rows_each as u64])?;
    let ib = g.expect(b, &[cols as u64, rows_each as u64])?;
    let ic = g.expect(c, &[cols as u64, rows_each as u64])?;
    mat_from(g, src, ops, a, &[ia, ib, ic], 3 * rows_each, cols)
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Voxtral, String> {
    if g.get_str("general.architecture")? != "voxtral" {
        return Err(String::from("not a voxtral model"));
    }
    let sample_rate = key_usize(g, "stt.frontend.sample_rate")?;
    let n_mels = key_usize(g, "stt.frontend.num_mels")?;
    let n_fft = key_usize(g, "stt.frontend.n_fft")?;
    let hop_length = key_usize(g, "stt.frontend.hop_length")?;
    let chunk_length_s = key_usize(g, "stt.frontend.chunk_length_s").unwrap_or(30);
    let n_bins = (n_fft / 2 + 1) as u64;
    let filters = host(g, src, "frontend.mel_filterbank", &[n_bins, n_mels as u64])?;

    let enc_n_layers = key_usize(g, "voxtral.encoder.n_layers")?;
    let enc_d = key_usize(g, "voxtral.encoder.d_model")?;
    let enc_heads = key_usize(g, "voxtral.encoder.n_heads")?;
    let enc_dk = key_usize(g, "voxtral.encoder.head_dim").unwrap_or(enc_d / enc_heads);
    let enc_d_ff = key_usize(g, "voxtral.encoder.d_ff")?;
    let max_source_positions = key_usize(g, "voxtral.encoder.max_source_positions")?;
    let downsample_factor = key_usize(g, "voxtral.encoder.downsample_factor").unwrap_or(4);

    if enc_heads == 0 || enc_heads * enc_dk != enc_d || downsample_factor == 0 || max_source_positions % downsample_factor != 0 {
        return Err(String::from("bad voxtral encoder hyperparameters"));
    }

    let dec_n_layers = key_usize(g, "voxtral.decoder.n_layers")?;
    let d = key_usize(g, "voxtral.decoder.d_model")?;
    let heads = key_usize(g, "voxtral.decoder.n_heads")?;
    let kv_heads = key_usize(g, "voxtral.decoder.n_kv_heads")?;
    let dk = key_usize(g, "voxtral.decoder.head_dim")?;
    let d_ff = key_usize(g, "voxtral.decoder.d_ff")?;
    let dec_eps = g.get_f64("voxtral.decoder.rms_norm_eps")? as f32;
    let rope_theta = g.get_f64("voxtral.decoder.rope_theta")?;
    let vocab_n = key_usize(g, "voxtral.decoder.vocab_size")?;
    let max_pos = key_usize(g, "voxtral.decoder.max_position_embeddings").unwrap_or(MAX_DECODE_SEQ);
    let max_seq = max_pos.min(MAX_DECODE_SEQ);

    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || dk == 0 || dk % 2 != 0 {
        return Err(String::from("bad voxtral decoder hyperparameters"));
    }

    let conv1 = mat2d(g, src, ops, "enc.conv1.weight", enc_d, n_mels * 3)?;
    let conv1_b = vecw(g, src, ops, "enc.conv1.bias", enc_d)?;
    let conv2 = mat2d(g, src, ops, "enc.conv2.weight", enc_d, enc_d * 3)?;
    let conv2_b = vecw(g, src, ops, "enc.conv2.bias", enc_d)?;
    let enc_pos = host(g, src, "enc.embed_positions.weight", &[enc_d as u64, max_source_positions as u64])?;

    let zeros = vec![0.0f32; enc_d];
    let mut enc_layers = Vec::with_capacity(enc_n_layers);
    for i in 0..enc_n_layers {
        let p = |s: &str| format!("enc.blk.{}.{}", i, s);
        let qb = host(g, src, &p("attn_q.bias"), &[enc_d as u64])?;
        let vb = host(g, src, &p("attn_v.bias"), &[enc_d as u64])?;
        let mut qkv_bias = Vec::with_capacity(3 * enc_d);
        qkv_bias.extend_from_slice(&qb);
        qkv_bias.extend_from_slice(&zeros);
        qkv_bias.extend_from_slice(&vb);
        let qkv_b = ops.weight_f32(&qkv_bias, 1, 3 * enc_d).map_err(|e| format!("{}: {}", p("attn_q.bias"), e))?;
        enc_layers.push(EncLayer {
            ln_attn: norm(g, src, ops, &p("attn_norm"), enc_d)?,
            qkv: stacked_triple(g, src, ops, &p("attn_q.weight"), &p("attn_k.weight"), &p("attn_v.weight"), enc_d, enc_d)?,
            qkv_b,
            out: mat2d(g, src, ops, &p("attn_out.weight"), enc_d, enc_d)?,
            out_b: vecw(g, src, ops, &p("attn_out.bias"), enc_d)?,
            ln_mlp: norm(g, src, ops, &p("ffn_norm"), enc_d)?,
            ff_in: mat2d(g, src, ops, &p("ffn_up.weight"), enc_d_ff, enc_d)?,
            ff_in_b: vecw(g, src, ops, &p("ffn_up.bias"), enc_d_ff)?,
            ff_out: mat2d(g, src, ops, &p("ffn_down.weight"), enc_d, enc_d_ff)?,
            ff_out_b: vecw(g, src, ops, &p("ffn_down.bias"), enc_d)?,
        });
    }
    let enc_norm = norm(g, src, ops, "enc.norm", enc_d)?;

    let proj_in = enc_d * downsample_factor;
    let proj_l1 = mat2d(g, src, ops, "proj.linear_1.weight", d, proj_in)?;
    let proj_l2 = mat2d(g, src, ops, "proj.linear_2.weight", d, d)?;

    let embed_rows = HostRows::from_gguf(g, src, "dec.embed_tokens.weight", vocab_n, d)?;
    let d_q = heads * dk;
    let d_kv = kv_heads * dk;
    let mut dec_layers = Vec::with_capacity(dec_n_layers);
    for i in 0..dec_n_layers {
        let p = |s: &str| format!("dec.blk.{}.{}", i, s);
        dec_layers.push(DecLayer {
            norm_self: vecw(g, src, ops, &p("attn_norm.weight"), d)?,
            self_q: mat2d(g, src, ops, &p("attn_q.weight"), d_q, d)?,
            self_k: mat2d(g, src, ops, &p("attn_k.weight"), d_kv, d)?,
            self_v: mat2d(g, src, ops, &p("attn_v.weight"), d_kv, d)?,
            self_out: mat2d(g, src, ops, &p("attn_out.weight"), d, d_q)?,
            norm_ff: vecw(g, src, ops, &p("ffn_norm.weight"), d)?,
            ff_gate_up: stacked_pair(g, src, ops, &p("ffn_gate.weight"), &p("ffn_up.weight"), d_ff, d)?,
            ff_down: mat2d(g, src, ops, &p("ffn_down.weight"), d, d_ff)?,
        });
    }
    let dec_norm = vecw(g, src, ops, "dec.norm.weight", d)?;
    let lm_head = mat2d(g, src, ops, "dec.lm_head.weight", vocab_n, d)?;

    let bos = key_usize(g, "voxtral.tokens.bos").unwrap_or(1);
    let eos = key_usize(g, "voxtral.tokens.eos").unwrap_or(2);
    let inst = key_usize(g, "voxtral.tokens.inst").unwrap_or(3);
    let end_inst = key_usize(g, "voxtral.tokens.end_inst").unwrap_or(4);
    let pad = key_usize(g, "voxtral.tokens.pad").unwrap_or(11);
    let audio_tok = key_usize(g, "voxtral.tokens.audio").unwrap_or(24);
    let begin_audio = key_usize(g, "voxtral.tokens.begin_audio").unwrap_or(25);
    let transcribe = key_usize(g, "voxtral.tokens.transcribe").unwrap_or(34);
    let num_special = key_usize(g, "voxtral.tokens.num_special").unwrap_or(1000);

    let lang_prefix: Vec<usize> = g
        .get_ints("voxtral.tokens.lang_prefix")
        .unwrap_or_default()
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let lang_codes = g.get_strings("voxtral.languages.codes").unwrap_or_default();
    let lang_ids = g.get_ints("voxtral.languages.token_ids").unwrap_or_default();
    let mut languages = Vec::new();
    for (c, id) in lang_codes.into_iter().zip(lang_ids) {
        languages.push((c, id as usize));
    }

    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    if vocab.len() != vocab_n {
        return Err(format!("voxtral: vocab has {} tokens, expected {}", vocab.len(), vocab_n));
    }

    Ok(Voxtral {
        sample_rate,
        n_mels,
        n_fft,
        hop_length,
        chunk_length_s,
        filters,
        enc_d,
        enc_heads,
        enc_dk,
        enc_d_ff,
        max_source_positions,
        downsample_factor,
        conv1,
        conv1_b,
        conv2,
        conv2_b,
        enc_pos,
        enc_layers,
        enc_norm,
        proj_l1,
        proj_l2,
        d,
        heads,
        kv_heads,
        dk,
        d_ff,
        dec_eps,
        rope_theta,
        vocab_n,
        max_seq,
        embed_rows,
        dec_layers,
        dec_norm,
        lm_head,
        bos,
        eos,
        inst,
        end_inst,
        pad,
        audio_tok,
        begin_audio,
        transcribe,
        num_special,
        lang_prefix,
        languages,
        vocab,
    })
}

impl Voxtral {
    /// Number of projected audio tokens per 30s chunk (`1500 / 4 = 375`).
    pub fn chunk_audio_tokens(&self) -> usize {
        self.max_source_positions / self.downsample_factor
    }

    /// Number of 16 kHz PCM samples per 30s chunk (`480000`).
    pub fn chunk_samples(&self) -> usize {
        self.sample_rate * self.chunk_length_s
    }

    /// Maximum 30s chunks that fit in one decode pass while leaving room for
    /// generated text tokens.
    pub fn max_chunks_per_pass(&self) -> usize {
        let tok_per_chunk = self.chunk_audio_tokens();
        // Reserve at least 512 tokens for prompt + output.
        let avail = self.max_seq.saturating_sub(512);
        (avail / tok_per_chunk).max(1)
    }

    /// Suffix tokens after the audio embeddings: `[END_INST, (lang:xx), TRANSCRIBE]`.
    pub fn suffix_tokens(&self, lang: Option<&str>) -> Result<Vec<usize>, String> {
        let mut out = vec![self.end_inst];
        if let Some(code) = lang {
            let norm = code.trim().to_ascii_lowercase();
            if !norm.is_empty() && norm != "auto" {
                let Some(&(_, id)) = self.languages.iter().find(|(c, _)| c == &norm) else {
                    return Err(format!("unsupported language '{}'", code));
                };
                out.extend_from_slice(&self.lang_prefix);
                out.push(id);
            }
        }
        out.push(self.transcribe);
        Ok(out)
    }

    pub fn plan(&self, ops: &mut dyn Ops, cap_chunks: usize, cap_seq: usize) -> Result<Plan, EngineError> {
        let cap_chunks = cap_chunks.max(1);
        let cap_seq = cap_seq.min(self.max_seq).max(self.chunk_audio_tokens() * cap_chunks + 64);
        let cap_rows = PREFILL_CHUNK.min(cap_seq);
        let n_ctx = self.max_source_positions;
        let enc_d = self.enc_d;
        let d = self.d;
        let d_q = self.heads * self.dk;
        let d_kv = self.kv_heads * self.dk;
        let chunk_toks = self.chunk_audio_tokens();
        let a = ops.arena_create();
        let res = (|| -> Result<Plan, EngineError> {
            let enc_pos = ops.buffer(a, n_ctx * enc_d)?;
            ops.write(enc_pos, &self.enc_pos)?;

            let mut self_k = Vec::with_capacity(self.dec_layers.len());
            let mut self_v = Vec::with_capacity(self.dec_layers.len());
            for _ in 0..self.dec_layers.len() {
                self_k.push(ops.buffer(a, cap_seq * d_kv)?);
                self_v.push(ops.buffer(a, cap_seq * d_kv)?);
            }
            let dec_rope = ops.buffer(a, cap_seq * self.dk)?;
            let mut rt = Vec::new();
            crate::cohere_v2::rope_table(cap_seq, self.dk, self.rope_theta, &mut rt);
            ops.write(dec_rope, &rt)?;

            Ok(Plan {
                arena: a,
                cap_chunks,
                cap_seq,
                cap_rows,
                col1: ops.buffer(a, 2 * n_ctx * self.n_mels * 3)?,
                c1: ops.buffer(a, 2 * n_ctx * enc_d)?,
                col2: ops.buffer(a, n_ctx * 3 * enc_d)?,
                enc_x: ops.buffer(a, n_ctx * enc_d)?,
                enc_h: ops.buffer(a, n_ctx * enc_d)?,
                enc_qkv: ops.buffer(a, n_ctx * 3 * enc_d)?,
                enc_att: ops.buffer(a, n_ctx * enc_d)?,
                enc_ff: ops.buffer(a, n_ctx * self.enc_d_ff)?,
                enc_pos,
                proj_h: ops.buffer(a, chunk_toks * d)?,
                audio_embeds: ops.buffer(a, cap_chunks * chunk_toks * d)?,
                self_k,
                self_v,
                dec_rope,
                dec_x: ops.buffer(a, cap_rows * d)?,
                dec_h: ops.buffer(a, cap_rows * d)?,
                dec_q: ops.buffer(a, cap_rows * d_q)?,
                dec_k_tmp: ops.buffer(a, cap_rows * d_kv)?,
                dec_att: ops.buffer(a, cap_rows * d_q)?,
                dec_ff_big: ops.buffer(a, cap_rows * 2 * self.d_ff)?,
                dec_ff: ops.buffer(a, cap_rows * self.d_ff)?,
                logits: ops.buffer(a, self.vocab_n + 1)?,
            })
        })();
        if res.is_err() {
            ops.arena_free(a);
        }
        res
    }

    /// Build conv1 im2col input `[2 * n_ctx][n_mels * 3]` from a 30s chunk's mel.
    pub fn conv1_input(&self, mel: &Mel, out: &mut Vec<f32>) {
        let nm = self.n_mels;
        let t_len = 2 * self.max_source_positions;
        out.clear();
        out.resize(t_len * nm * 3, 0.0);
        let avail = t_len.min(mel.n_len);
        for c in 0..nm {
            let row = &mel.data[c * mel.n_len..c * mel.n_len + avail];
            for t in 0..t_len {
                for k in 0..3 {
                    if t + k >= 1 && t + k - 1 < avail {
                        out[t * nm * 3 + c * 3 + k] = row[t + k - 1];
                    }
                }
            }
        }
    }

    /// Compute mel + encode + project `chunk_pcm` (at most 30s) into
    /// `plan.audio_embeds[chunk_idx * chunk_toks ..]`.
    pub fn encode_chunk(
        &self,
        ops: &mut dyn Ops,
        plan: &Plan,
        chunk_idx: usize,
        chunk_pcm: &[f32],
        tables: &Tables,
        par: &dyn Parallel,
        col1_host: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        let mel = whisper_mel::log_mel(chunk_pcm, &self.filters, self.n_mels, self.n_fft / 2 + 1, tables, par);
        self.conv1_input(&mel, col1_host);
        ops.upload(plan.col1, col1_host)?;
        self.queue_encoder_chunk(ops, plan, chunk_idx);
        Ok(())
    }

    /// Queue audio encoder + multimodal projector for one 30s chunk whose
    /// conv1 im2col input is in `plan.col1`.
    pub fn queue_encoder_chunk(&self, ops: &mut dyn Ops, plan: &Plan, chunk_idx: usize) {
        let n_ctx = self.max_source_positions;
        let enc_d = self.enc_d;
        let enc_heads = self.enc_heads;
        let enc_dk = self.enc_dk;
        let chunk_toks = self.chunk_audio_tokens();

        ops.matmul(plan.col1, &self.conv1, Some(&self.conv1_b), plan.c1, 2 * n_ctx, Act::Gelu, 0.0);
        ops.im2col_k3(plan.c1, plan.col2, 2 * n_ctx, enc_d, 2);
        ops.matmul(plan.col2, &self.conv2, Some(&self.conv2_b), plan.enc_x, n_ctx, Act::Gelu, 0.0);
        ops.add(plan.enc_pos, plan.enc_x, n_ctx * enc_d);
        for l in &self.enc_layers {
            ops.layer_norm(plan.enc_x, plan.enc_h, n_ctx, enc_d, &l.ln_attn.gamma, &l.ln_attn.beta, ENC_EPS);
            ops.matmul(plan.enc_h, &l.qkv, Some(&l.qkv_b), plan.enc_qkv, n_ctx, Act::None, 0.0);
            ops.attention(plan.enc_qkv, plan.enc_att, n_ctx, enc_heads, enc_dk, None);
            ops.matmul(plan.enc_att, &l.out, Some(&l.out_b), plan.enc_x, n_ctx, Act::None, 1.0);
            ops.layer_norm(plan.enc_x, plan.enc_h, n_ctx, enc_d, &l.ln_mlp.gamma, &l.ln_mlp.beta, ENC_EPS);
            ops.matmul(plan.enc_h, &l.ff_in, Some(&l.ff_in_b), plan.enc_ff, n_ctx, Act::Gelu, 0.0);
            ops.matmul(plan.enc_ff, &l.ff_out, Some(&l.ff_out_b), plan.enc_x, n_ctx, Act::None, 1.0);
        }
        ops.layer_norm(plan.enc_x, plan.enc_h, n_ctx, enc_d, &self.enc_norm.gamma, &self.enc_norm.beta, ENC_EPS);

        // Reshape [1500][1280] -> [375][5120] is a zero-copy view in row-major.
        ops.matmul(plan.enc_h, &self.proj_l1, None, plan.proj_h, chunk_toks, Act::Gelu, 0.0);
        let dst = plan.audio_embeds.view(chunk_idx * chunk_toks * self.d);
        ops.matmul(plan.proj_h, &self.proj_l2, None, dst, chunk_toks, Act::None, 0.0);
    }

    pub fn embed(&self, tokens: &[usize], out: &mut [f32]) {
        let d = self.d;
        for (r, &tok) in tokens.iter().enumerate() {
            self.embed_rows.row(tok.min(self.vocab_n - 1), &mut out[r * d..(r + 1) * d]);
        }
    }

    /// Queue `rows` decoder tokens at positions `p0 .. p0 + rows` whose
    /// embeddings are in `plan.dec_x`. When `want_logits` is true, also
    /// compute logits for the last row (`rows - 1`) into `plan.logits`.
    pub fn queue_tokens(&self, ops: &mut dyn Ops, plan: &Plan, rows: usize, p0: usize, want_logits: bool) {
        let d = self.d;
        let heads = self.heads;
        let kv_heads = self.kv_heads;
        let dk = self.dk;
        let d_q = heads * dk;
        let d_kv = kv_heads * dk;
        let eps = self.dec_eps;
        let rope = plan.dec_rope.view(p0 * dk);
        for (li, l) in self.dec_layers.iter().enumerate() {
            ops.rms_norm(plan.dec_x, plan.dec_h, rows, d, &l.norm_self, eps);
            ops.matmul(plan.dec_h, &l.self_q, None, plan.dec_q, rows, Act::None, 0.0);
            ops.matmul(plan.dec_h, &l.self_k, None, plan.dec_k_tmp, rows, Act::None, 0.0);
            ops.matmul(plan.dec_h, &l.self_v, None, plan.self_v[li].view(p0 * d_kv), rows, Act::None, 0.0);
            ops.rope(plan.dec_q, plan.dec_att, rows, heads, dk, rope);
            ops.rope(plan.dec_k_tmp, plan.self_k[li].view(p0 * d_kv), rows, kv_heads, dk, rope);
            ops.gqa(plan.dec_att, d_q, plan.self_k[li], plan.self_v[li], d_kv, plan.dec_q, rows, p0 + rows, heads, kv_heads, dk, Some(p0));
            ops.matmul(plan.dec_q, &l.self_out, None, plan.dec_x, rows, Act::None, 1.0);

            ops.rms_norm(plan.dec_x, plan.dec_h, rows, d, &l.norm_ff, eps);
            ops.matmul(plan.dec_h, &l.ff_gate_up, None, plan.dec_ff_big, rows, Act::None, 0.0);
            ops.swiglu(plan.dec_ff_big, plan.dec_ff, rows, self.d_ff);
            ops.matmul(plan.dec_ff, &l.ff_down, None, plan.dec_x, rows, Act::None, 1.0);
        }
        if want_logits {
            let last = plan.dec_x.view((rows - 1) * d);
            ops.rms_norm(last, plan.dec_h, 1, d, &self.dec_norm, eps);
            ops.matmul(plan.dec_h, &self.lm_head, None, plan.logits, 1, Act::None, 0.0);
        }
    }

    /// Prefill `[BOS, INST, BEGIN_AUDIO, audio_embeds(0..n_audio), suffix...]`
    /// in chunks of `plan.cap_rows`, then greedily decode until EOS or
    /// `plan.cap_seq`.
    pub fn greedy(
        &self,
        ops: &mut dyn Ops,
        plan: &Plan,
        n_audio: usize,
        suffix: &[usize],
        host: &mut Vec<f32>,
    ) -> Result<Vec<usize>, EngineError> {
        let d = self.d;
        let prefix = [self.bos, self.inst, self.begin_audio];
        let prompt_len = prefix.len() + n_audio + suffix.len();
        if prompt_len >= plan.cap_seq {
            return Err(EngineError::Failed(String::from("voxtral prompt exceeds plan capacity")));
        }

        // 1. Prefill prefix tokens (3 tokens).
        host.resize(prefix.len().max(suffix.len()).max(1) * d, 0.0);
        self.embed(&prefix, &mut host[..prefix.len() * d]);
        ops.upload(plan.dec_x, &host[..prefix.len() * d])?;
        self.queue_tokens(ops, plan, prefix.len(), 0, false);

        // 2. Prefill projected audio embeddings directly from device buffer in chunks.
        let mut pos = prefix.len();
        let mut done = 0;
        while done < n_audio {
            let rows = (n_audio - done).min(plan.cap_rows);
            ops.copy(plan.audio_embeds.view(done * d), plan.dec_x, rows * d)?;
            self.queue_tokens(ops, plan, rows, pos, false);
            done += rows;
            pos += rows;
        }

        // 3. Prefill suffix tokens (`[/INST] (lang:xx) [TRANSCRIBE]`) and produce first logits.
        self.embed(suffix, &mut host[..suffix.len() * d]);
        ops.upload(plan.dec_x, &host[..suffix.len() * d])?;
        self.queue_tokens(ops, plan, suffix.len(), pos, true);
        pos += suffix.len();

        // 4. Autoregressive greedy decode.
        let mut out: Vec<usize> = Vec::new();
        loop {
            let tok = ops.argmax(plan.logits, self.vocab_n)?;
            if tok == self.eos {
                break;
            }
            out.push(tok);
            if pos >= plan.cap_seq {
                break;
            }
            self.embed(&[tok], &mut host[..d]);
            ops.upload(plan.dec_x, &host[..d])?;
            self.queue_tokens(ops, plan, 1, pos, true);
            pos += 1;
        }
        Ok(out)
    }

    /// Decode Tekken BPE token IDs back to UTF-8 text, skipping control tokens.
    pub fn detokenize(&self, tokens: &[usize]) -> String {
        detokenize_tekken(&self.vocab, self.num_special, tokens)
    }
}

/// Invert GPT-2's `bytes_to_unicode()` bijection used when storing Tekken bytes
/// in `tokenizer.ggml.tokens`.
fn unicode_to_byte(c: char) -> Option<u8> {
    let cp = c as u32;
    if (33..=126).contains(&cp) || (161..=172).contains(&cp) || (174..=255).contains(&cp) {
        return Some(cp as u8);
    }
    if !(256..324).contains(&cp) {
        return None;
    }
    let idx = (cp - 256) as usize;
    let mut n = 0usize;
    for b in 0u32..=255 {
        let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if !direct {
            if n == idx {
                return Some(b as u8);
            }
            n += 1;
        }
    }
    None
}

pub fn detokenize_tekken(vocab: &[String], num_special: usize, tokens: &[usize]) -> String {
    let mut bytes: Vec<u8> = Vec::new();
    for &tok in tokens {
        if tok < num_special || tok >= vocab.len() {
            continue;
        }
        for c in vocab[tok].chars() {
            if let Some(b) = unicode_to_byte(c) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
            }
        }
    }
    String::from_utf8_lossy(&bytes).trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tekken_byte_unicode_roundtrip() {
        // Verify all 256 bytes invert uniquely.
        let mut seen = [false; 256];
        let mut direct_or_mapped = Vec::new();
        for b in 0u32..=255 {
            if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
                direct_or_mapped.push((b as u8, char::from_u32(b).unwrap()));
            }
        }
        let mut extra = 0u32;
        for b in 0u32..=255 {
            if !((33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)) {
                direct_or_mapped.push((b as u8, char::from_u32(256 + extra).unwrap()));
                extra += 1;
            }
        }
        for (b, ch) in direct_or_mapped {
            assert_eq!(unicode_to_byte(ch), Some(b));
            seen[b as usize] = true;
        }
        assert!(seen.iter().all(|&x| x));
    }

    #[test]
    fn detokenize_handles_utf8_and_skips_specials() {
        // "Hello, café!" with space encoded as U+0120 ('Ġ') and UTF-8 bytes of 'é' (0xC3 0xA9).
        let mut vocab = vec![String::new(); 1004];
        vocab[1] = String::from("<s>");
        vocab[2] = String::from("</s>");
        vocab[1000] = String::from("Hello,");
        vocab[1001] = format!("{}caf", char::from_u32(256 + 32).unwrap());
        vocab[1002] = format!("{}{}", char::from_u32(0xC3).unwrap(), char::from_u32(0xA9).unwrap());
        vocab[1003] = String::from("!");
        assert_eq!(detokenize_tekken(&vocab, 1000, &[1, 1000, 1001, 1002, 1003, 2]), "Hello, café!");
    }

    #[test]
    fn real_model_transcribes_when_env_set() {
        let Ok(gguf_path) = std::env::var("VOXASR_TEST_VOXTRAL_GGUF") else {
            return;
        };
        let Ok(wav_path) = std::env::var("VOXASR_TEST_WAV") else {
            return;
        };
        let src = crate::gguf::FileSource::open(&gguf_path).expect("open gguf");
        let g = crate::gguf::read_header(&src).expect("parse gguf");
        let par = std::sync::Arc::new(crate::par::Scoped(4));
        let mut loader = crate::cpu::CpuLoader::new(par.clone());
        let model = load(&g, &src, &mut loader).expect("load voxtral");
        let weights = loader.finish();
        let mut ops = crate::cpu::CpuOps::new(weights, &crate::kernels::PORTABLE, par.clone());
        let wav_bytes = std::fs::read(&wav_path).expect("read wav");
        let pcm = crate::wav::parse(&wav_bytes).expect("parse wav");
        let chunk_samples = model.chunk_samples();
        let n_chunks = pcm.len().div_ceil(chunk_samples).max(1).min(model.max_chunks_per_pass());
        let n_audio = n_chunks * model.chunk_audio_tokens();
        let plan = model.plan(&mut ops, n_chunks, n_audio + 512).expect("plan");
        let tables = Tables::new();
        let mut col1 = Vec::new();
        for ci in 0..n_chunks {
            let a = ci * chunk_samples;
            let b = (a + chunk_samples).min(pcm.len());
            model.encode_chunk(&mut ops, &plan, ci, &pcm[a..b], &tables, par.as_ref(), &mut col1).expect("encode");
        }
        let suffix = model.suffix_tokens(Some("en")).expect("suffix");
        let mut host = Vec::new();
        let tokens = model.greedy(&mut ops, &plan, n_audio, &suffix, &mut host).expect("decode");
        let text = model.detokenize(&tokens);
        assert!(!text.is_empty(), "expected non-empty transcript");
        ops.arena_free(plan.arena);
    }
}
