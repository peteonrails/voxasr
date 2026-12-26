//! Moonshine (`general.architecture = moonshine`): raw 16 kHz waveform ->
//! 3-layer Conv1d + GroupNorm frontend -> partial-RoPE Transformer encoder ->
//! causal partial-RoPE Transformer decoder with KV cache and cross-attention ->
//! greedy autoregressive decoding.
//!
//! Architecture (matching HuggingFace Optimum `encoder_model.onnx` and
//! `decoder_model_merged.onnx` for `moonshine-tiny`, `moonshine-base`, and
//! `moonshine-base-ja`):
//!
//! ```text
//! Frontend (host conv1 + device conv2/conv3):
//!   x = GroupNorm(1, d, Tanh(Conv1d(pcm, k=127, s=64, no bias)))
//!   x = GELU(Conv1d(x, k=7, s=3))             [t2][2d]
//!   x = GELU(Conv1d(x, k=3, s=2))             [t3][d]
//!
//! Encoder (enc_layers, pre-LN without bias, eps=1e-5):
//!   x += SelfAttn_RoPE(LN(x))                 (partial interleaved RoPE, rotary_dim=32)
//!   x += fc2(GELU(fc1(LN(x))))
//!   enc = LN_final(x)
//!
//! Decoder (dec_layers, pre-LN without bias, eps=1e-5, tied lm_head):
//!   x = E[token]
//!   x += SelfAttn_RoPE(LN(x))                 (causal, KV cached)
//!   x += CrossAttn(LN(x), enc)                (K/V precomputed once)
//!   x += down(SwiGLU(up(LN(x))))              (up halves pre-swapped to [gate; value])
//!   logits = LN_final(x) . E^T
//! ```

use crate::cohere::HostRows;
use crate::gguf::{Gguf, TensorSource};
use crate::load::{host, key_usize, mat, mat_from, vecw};
use crate::ops::{conv_len, Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};
use crate::par::{rows_mut, Parallel};

pub struct EncLayer {
    pub norm_attn: Weight,
    pub q: Weight,
    pub k: Weight,
    pub v: Weight,
    pub o: Weight,
    pub norm_ff: Weight,
    pub fc1: Weight,
    pub fc1_b: Weight,
    pub fc2: Weight,
    pub fc2_b: Weight,
}

pub struct DecLayer {
    pub norm_self: Weight,
    pub self_q: Weight,
    /// Self-attention keys and values stacked: [2d][d].
    pub self_kv: Weight,
    pub self_out: Weight,
    pub norm_cross: Weight,
    pub cross_q: Weight,
    /// Cross-attention keys and values stacked: [2d][d].
    pub cross_kv: Weight,
    pub cross_out: Weight,
    pub norm_ff: Weight,
    /// Pre-swapped [gate; value] projection: [2 * dec_d_ff][d].
    pub ff_up: Weight,
    pub ff_up_b: Weight,
    pub ff_down: Weight,
    pub ff_down_b: Weight,
}

pub struct Moonshine {
    pub sample_rate: usize,
    pub d: usize,
    pub heads: usize,
    pub enc_d_ff: usize,
    pub dec_d_ff: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub max_seq: usize,
    pub vocab_n: usize,
    pub bos: usize,
    pub eos: usize,

    /// Host frontend conv1 weight [d][127] and GroupNorm(1, d) affine params.
    pub conv1_w: Vec<f32>,
    pub gn_w: Vec<f32>,
    pub gn_b: Vec<f32>,

    /// Shared [d] zero vector for bias-free LayerNorm.
    pub zero_bias: Weight,
    pub conv2_w: Weight,
    pub conv2_b: Weight,
    pub conv3_w: Weight,
    pub conv3_b: Weight,
    pub enc_layers: Vec<EncLayer>,
    pub enc_norm: Weight,

    /// Token embeddings [vocab_n][d], also used as the tied output head.
    pub embed: Weight,
    pub embed_rows: HostRows,
    pub dec_layers: Vec<DecLayer>,
    pub dec_norm: Weight,
    pub vocab: Vec<String>,
}

/// Activation buffers for one Moonshine transcription session, all in one arena.
pub struct Plan {
    pub arena: ArenaId,
    pub cap_t1: usize,
    pub cap_t2: usize,
    pub cap_t3: usize,

    pub c1: Buf,
    pub u2: Buf,
    pub c2: Buf,
    pub u3: Buf,
    pub enc_x: Buf,
    pub enc_h: Buf,
    pub enc_q: Buf,
    pub enc_k: Buf,
    pub enc_v: Buf,
    pub enc_att: Buf,
    pub enc_ff: Buf,
    pub enc_out: Buf,
    pub enc_rope: Buf,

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

/// Output frame counts `(t1, t2, t3)` of Moonshine's 3-layer conv frontend.
pub fn frontend_lens(n_samples: usize) -> (usize, usize, usize) {
    let t1 = conv_len(n_samples, 127, 64, 0);
    let t2 = conv_len(t1, 7, 3, 0);
    let t3 = conv_len(t2, 3, 2, 0);
    (t1, t2, t3)
}

/// Build an interleaved RoPE cos/sin table `[max_pos][dk]` with partial rotation:
/// the first `rotary_dim / 2` frequency pairs rotate with `rope_theta`, and the
/// remaining pairs `(rotary_dim / 2)..(dk / 2)` use `cos = 1, sin = 0` (identity).
pub fn build_rope_table(max_pos: usize, dk: usize, rotary_dim: usize, rope_theta: f32) -> Vec<f32> {
    let half = dk / 2;
    let rot_half = rotary_dim / 2;
    let mut inv_freq = vec![0.0f32; rot_half];
    for e in 0..rot_half {
        inv_freq[e] = rope_theta.powf(-((2 * e) as f32) / (rotary_dim as f32));
    }
    let mut table = vec![0.0f32; max_pos * dk];
    for pos in 0..max_pos {
        let p = pos as f32;
        let row = &mut table[pos * dk..(pos + 1) * dk];
        for e in 0..rot_half {
            let angle = p * inv_freq[e];
            row[e] = angle.cos();
            row[half + e] = angle.sin();
        }
        for e in rot_half..half {
            row[e] = 1.0;
            row[half + e] = 0.0;
        }
    }
    table
}

/// Decode Moonshine BPE token IDs to UTF-8 text.
/// Drops special tokens (`<s>`, `</s>`, `<unk>`, `<<...>>`), decodes `<0xHH>`
/// byte fallback tokens, replaces SentencePiece `▁` (U+2581) with space, and trims.
pub fn detokenize(vocab: &[String], tokens: &[usize]) -> String {
    let mut bytes: Vec<u8> = Vec::new();
    for &t in tokens {
        let Some(p) = vocab.get(t) else { continue };
        if p == "<s>" || p == "</s>" || p == "<unk>" || (p.starts_with("<<") && p.ends_with(">>")) {
            continue;
        }
        let b = p.as_bytes();
        if b.len() == 6 && p.starts_with("<0x") && p.ends_with('>') {
            if let Ok(v) = u8::from_str_radix(&p[3..5], 16) {
                bytes.push(v);
                continue;
            }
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

fn stacked_kv(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, k_name: &str, v_name: &str, d: usize) -> Result<Weight, String> {
    let d64 = d as u64;
    let ki = g.expect(k_name, &[d64, d64])?;
    let vi = g.expect(v_name, &[d64, d64])?;
    mat_from(g, src, ops, k_name, &[ki, vi], 2 * d, d)
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Moonshine, String> {
    if g.get_str("general.architecture")? != "moonshine" {
        return Err(String::from("not a moonshine model"));
    }
    let sample_rate = key_usize(g, "moonshine.sample_rate")?;
    let d = key_usize(g, "moonshine.d_model")?;
    let heads = key_usize(g, "moonshine.n_heads")?;
    let enc_n = key_usize(g, "moonshine.enc_layers")?;
    let dec_n = key_usize(g, "moonshine.dec_layers")?;
    let enc_d_ff = key_usize(g, "moonshine.enc_d_ff")?;
    let dec_d_ff = key_usize(g, "moonshine.dec_d_ff")?;
    let rotary_dim = key_usize(g, "moonshine.rotary_dim")?;
    let rope_theta = g.get_f64("moonshine.rope_theta")? as f32;
    let eps = g.get_f64("moonshine.layer_norm_eps")? as f32;
    let max_seq = key_usize(g, "moonshine.max_seq_len")?;
    if heads == 0 || d % heads != 0 {
        return Err(String::from("bad moonshine head configuration"));
    }
    let dk = d / heads;
    if dk % 2 != 0 || rotary_dim % 2 != 0 || rotary_dim > dk {
        return Err(format!("bad moonshine rotary_dim {} for dk {}", rotary_dim, dk));
    }

    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    let vocab_n = vocab.len();
    let bos = g.get_u64("tokenizer.ggml.bos_token_id")? as usize;
    let eos = g.get_u64("tokenizer.ggml.eos_token_id")? as usize;

    let d64 = d as u64;
    let conv1_w = host(g, src, "enc.conv1.weight", &[127, d64])?;
    let gn_w = host(g, src, "enc.groupnorm.weight", &[d64])?;
    let gn_b = host(g, src, "enc.groupnorm.bias", &[d64])?;

    let zeros = vec![0.0f32; d];
    let zero_bias = ops.weight_f32(&zeros, 1, d).map_err(|e| format!("zero_bias: {}", e))?;

    let conv2_w = mat(g, src, ops, "enc.conv2.weight", &[(7 * d) as u64, (2 * d) as u64], 2 * d, 7 * d)?;
    let conv2_b = vecw(g, src, ops, "enc.conv2.bias", 2 * d)?;
    let conv3_w = mat(g, src, ops, "enc.conv3.weight", &[(6 * d) as u64, d64], d, 6 * d)?;
    let conv3_b = vecw(g, src, ops, "enc.conv3.bias", d)?;

    let mut enc_layers = Vec::with_capacity(enc_n);
    for l in 0..enc_n {
        let p = |s: &str| format!("enc.layers.{}.{}", l, s);
        enc_layers.push(EncLayer {
            norm_attn: vecw(g, src, ops, &p("norm_attn.weight"), d)?,
            q: mat(g, src, ops, &p("attn.q.weight"), &[d64, d64], d, d)?,
            k: mat(g, src, ops, &p("attn.k.weight"), &[d64, d64], d, d)?,
            v: mat(g, src, ops, &p("attn.v.weight"), &[d64, d64], d, d)?,
            o: mat(g, src, ops, &p("attn.o.weight"), &[d64, d64], d, d)?,
            norm_ff: vecw(g, src, ops, &p("norm_ff.weight"), d)?,
            fc1: mat(g, src, ops, &p("ff.fc1.weight"), &[d64, enc_d_ff as u64], enc_d_ff, d)?,
            fc1_b: vecw(g, src, ops, &p("ff.fc1.bias"), enc_d_ff)?,
            fc2: mat(g, src, ops, &p("ff.fc2.weight"), &[enc_d_ff as u64, d64], d, enc_d_ff)?,
            fc2_b: vecw(g, src, ops, &p("ff.fc2.bias"), d)?,
        });
    }
    let enc_norm = vecw(g, src, ops, "enc.norm.weight", d)?;

    let v64 = vocab_n as u64;
    let embed = mat(g, src, ops, "dec.embed.weight", &[d64, v64], vocab_n, d)?;
    let embed_rows = HostRows::from_gguf(g, src, "dec.embed.weight", vocab_n, d)?;

    let mut dec_layers = Vec::with_capacity(dec_n);
    for l in 0..dec_n {
        let p = |s: &str| format!("dec.layers.{}.{}", l, s);
        dec_layers.push(DecLayer {
            norm_self: vecw(g, src, ops, &p("norm_self.weight"), d)?,
            self_q: mat(g, src, ops, &p("self_attn.q.weight"), &[d64, d64], d, d)?,
            self_kv: stacked_kv(g, src, ops, &p("self_attn.k.weight"), &p("self_attn.v.weight"), d)?,
            self_out: mat(g, src, ops, &p("self_attn.o.weight"), &[d64, d64], d, d)?,
            norm_cross: vecw(g, src, ops, &p("norm_cross.weight"), d)?,
            cross_q: mat(g, src, ops, &p("cross_attn.q.weight"), &[d64, d64], d, d)?,
            cross_kv: stacked_kv(g, src, ops, &p("cross_attn.k.weight"), &p("cross_attn.v.weight"), d)?,
            cross_out: mat(g, src, ops, &p("cross_attn.o.weight"), &[d64, d64], d, d)?,
            norm_ff: vecw(g, src, ops, &p("norm_ff.weight"), d)?,
            ff_up: mat(g, src, ops, &p("ff.up.weight"), &[d64, (2 * dec_d_ff) as u64], 2 * dec_d_ff, d)?,
            ff_up_b: vecw(g, src, ops, &p("ff.up.bias"), 2 * dec_d_ff)?,
            ff_down: mat(g, src, ops, &p("ff.down.weight"), &[dec_d_ff as u64, d64], d, dec_d_ff)?,
            ff_down_b: vecw(g, src, ops, &p("ff.down.bias"), d)?,
        });
    }
    let dec_norm = vecw(g, src, ops, "dec.norm.weight", d)?;

    Ok(Moonshine {
        sample_rate,
        d,
        heads,
        enc_d_ff,
        dec_d_ff,
        rotary_dim,
        rope_theta,
        eps,
        max_seq,
        vocab_n,
        bos,
        eos,
        conv1_w,
        gn_w,
        gn_b,
        zero_bias,
        conv2_w,
        conv2_b,
        conv3_w,
        conv3_b,
        enc_layers,
        enc_norm,
        embed,
        embed_rows,
        dec_layers,
        dec_norm,
        vocab,
    })
}

impl Moonshine {
    /// Allocate activation buffers and upload RoPE tables for clips producing up
    /// to `cap_t1` conv1 frames.
    pub fn plan(&self, ops: &mut dyn Ops, cap_t1: usize) -> Result<Plan, EngineError> {
        let cap_t1 = cap_t1.max(13);
        let cap_t2 = conv_len(cap_t1, 7, 3, 0).max(3);
        let cap_t3 = conv_len(cap_t2, 3, 2, 0).max(1);
        let d = self.d;
        let dk = d / self.heads;
        let arena = ops.arena_create();

        let alloc = |ops: &mut dyn Ops, len: usize| -> Result<Buf, EngineError> { ops.buffer(arena, len) };

        let mut make = || -> Result<Plan, EngineError> {
            let c1 = alloc(ops, cap_t1 * d)?;
            let u2 = alloc(ops, cap_t2 * 7 * d)?;
            let c2 = alloc(ops, cap_t2 * 2 * d)?;
            let u3 = alloc(ops, cap_t3 * 6 * d)?;
            let enc_x = alloc(ops, cap_t3 * d)?;
            let enc_h = alloc(ops, cap_t3 * d)?;
            let enc_q = alloc(ops, cap_t3 * d)?;
            let enc_k = alloc(ops, cap_t3 * d)?;
            let enc_v = alloc(ops, cap_t3 * d)?;
            let enc_att = alloc(ops, cap_t3 * d)?;
            let enc_ff = alloc(ops, cap_t3 * self.enc_d_ff)?;
            let enc_out = alloc(ops, cap_t3 * d)?;
            let enc_rope = alloc(ops, cap_t3 * dk)?;

            let mut cross = Vec::with_capacity(self.dec_layers.len());
            let mut selfkv = Vec::with_capacity(self.dec_layers.len());
            for _ in 0..self.dec_layers.len() {
                cross.push(alloc(ops, cap_t3 * 2 * d)?);
                selfkv.push(alloc(ops, self.max_seq * 2 * d)?);
            }
            let dec_rope = alloc(ops, self.max_seq * dk)?;
            let dec_x = alloc(ops, d)?;
            let dec_h = alloc(ops, d)?;
            let dec_q = alloc(ops, d)?;
            let dec_att = alloc(ops, d)?;
            let dec_ff2 = alloc(ops, 2 * self.dec_d_ff)?;
            let dec_ff = alloc(ops, self.dec_d_ff)?;
            let logits = alloc(ops, self.vocab_n + 1)?;

            let enc_table = build_rope_table(cap_t3, dk, self.rotary_dim, self.rope_theta);
            ops.write(enc_rope, &enc_table)?;
            let dec_table = build_rope_table(self.max_seq, dk, self.rotary_dim, self.rope_theta);
            ops.write(dec_rope, &dec_table)?;

            Ok(Plan {
                arena,
                cap_t1,
                cap_t2,
                cap_t3,
                c1,
                u2,
                c2,
                u3,
                enc_x,
                enc_h,
                enc_q,
                enc_k,
                enc_v,
                enc_att,
                enc_ff,
                enc_out,
                enc_rope,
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

    /// Run conv1 (k=127, s=64) + tanh + GroupNorm(1, d) on host PCM into `out` (`[t1][d]`).
    pub fn frontend_conv1(&self, pcm: &[f32], out: &mut [f32], par: &dyn Parallel) -> usize {
        let t1 = conv_len(pcm.len(), 127, 64, 0);
        if t1 == 0 {
            return 0;
        }
        let d = self.d;
        let conv1_w = &self.conv1_w;
        let parts = (par.threads() * 2).min(t1).max(1);
        rows_mut(par, &mut out[..t1 * d], d, t1, parts, &|first, chunk| {
            for (r, row) in chunk.chunks_mut(d).enumerate() {
                let o = first + r;
                let x = &pcm[o * 64..o * 64 + 127];
                for c in 0..d {
                    let w = &conv1_w[c * 127..(c + 1) * 127];
                    let mut acc = 0.0f32;
                    for k in 0..127 {
                        acc += x[k] * w[k];
                    }
                    row[c] = acc.tanh();
                }
            }
        });

        // GroupNorm(num_groups=1, num_channels=d, eps): normalize over all t1 * d values.
        let n = t1 * d;
        let mut sum = 0.0f64;
        for i in 0..n {
            sum += out[i] as f64;
        }
        let mean = sum / (n as f64);
        let mut var_sum = 0.0f64;
        for i in 0..n {
            let diff = out[i] as f64 - mean;
            var_sum += diff * diff;
        }
        let inv_std = 1.0 / (var_sum / (n as f64) + self.eps as f64).sqrt();
        for o in 0..t1 {
            let row = &mut out[o * d..(o + 1) * d];
            for c in 0..d {
                let norm = ((row[c] as f64 - mean) * inv_std) as f32;
                row[c] = norm * self.gn_w[c] + self.gn_b[c];
            }
        }
        t1
    }

    /// Queue conv2, conv3, all encoder layers, final encoder norm, and every
    /// decoder layer's cross-attention K/V projection. Returns encoder frame count `t3`.
    pub fn queue_encode(&self, ops: &mut dyn Ops, plan: &Plan, t1: usize) -> usize {
        let d = self.d;
        let dk = d / self.heads;
        let t2 = conv_len(t1, 7, 3, 0);
        let t3 = conv_len(t2, 3, 2, 0);

        // conv2: [t1][d] -> unfold [t2][7*d] -> matmul+bias+gelu -> [t2][2*d]
        ops.unfold1d(plan.c1, plan.u2, t1, d, 7, 3, 0, false);
        ops.matmul(plan.u2, &self.conv2_w, Some(&self.conv2_b), plan.c2, t2, Act::Gelu, 0.0);

        // conv3: [t2][2*d] -> unfold [t3][6*d] -> matmul+bias+gelu -> [t3][d]
        ops.unfold1d(plan.c2, plan.u3, t2, 2 * d, 3, 2, 0, false);
        ops.matmul(plan.u3, &self.conv3_w, Some(&self.conv3_b), plan.enc_x, t3, Act::Gelu, 0.0);

        // Encoder transformer layers.
        for l in &self.enc_layers {
            ops.layer_norm(plan.enc_x, plan.enc_h, t3, d, &l.norm_attn, &self.zero_bias, self.eps);
            ops.matmul(plan.enc_h, &l.q, None, plan.enc_q, t3, Act::None, 0.0);
            ops.matmul(plan.enc_h, &l.k, None, plan.enc_k, t3, Act::None, 0.0);
            ops.matmul(plan.enc_h, &l.v, None, plan.enc_v, t3, Act::None, 0.0);
            ops.rope_interleaved(plan.enc_q, plan.enc_q, t3, self.heads, dk, plan.enc_rope);
            ops.rope_interleaved(plan.enc_k, plan.enc_k, t3, self.heads, dk, plan.enc_rope);
            ops.mha(plan.enc_q, d, plan.enc_k, plan.enc_v, d, plan.enc_att, t3, t3, self.heads, dk, None);
            ops.matmul(plan.enc_att, &l.o, None, plan.enc_x, t3, Act::None, 1.0);

            ops.layer_norm(plan.enc_x, plan.enc_h, t3, d, &l.norm_ff, &self.zero_bias, self.eps);
            ops.matmul(plan.enc_h, &l.fc1, Some(&l.fc1_b), plan.enc_ff, t3, Act::Gelu, 0.0);
            ops.matmul(plan.enc_ff, &l.fc2, Some(&l.fc2_b), plan.enc_x, t3, Act::None, 1.0);
        }

        ops.layer_norm(plan.enc_x, plan.enc_out, t3, d, &self.enc_norm, &self.zero_bias, self.eps);

        // Precompute cross-attention K and V for every decoder layer.
        for (l, c) in self.dec_layers.iter().zip(plan.cross.iter()) {
            ops.matmul(plan.enc_out, &l.cross_kv, None, *c, t3, Act::None, 0.0);
        }

        t3
    }

    /// Queue one autoregressive decoder step at position `pos` against `t3` encoder frames,
    /// reading the token embedding already uploaded to `plan.dec_x` and writing logits to `plan.logits`.
    pub fn queue_decode_step(&self, ops: &mut dyn Ops, plan: &Plan, pos: usize, t3: usize) {
        let d = self.d;
        let dk = d / self.heads;
        let rope_pos = plan.dec_rope.view(pos * dk);

        for (li, l) in self.dec_layers.iter().enumerate() {
            let kv = plan.selfkv[li];
            let kv_cur = kv.view(pos * 2 * d);

            // Causal self-attention with partial interleaved RoPE.
            ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &l.norm_self, &self.zero_bias, self.eps);
            ops.matmul(plan.dec_h, &l.self_q, None, plan.dec_q, 1, Act::None, 0.0);
            ops.matmul(plan.dec_h, &l.self_kv, None, kv_cur, 1, Act::None, 0.0);
            ops.rope_interleaved(plan.dec_q, plan.dec_q, 1, self.heads, dk, rope_pos);
            ops.rope_interleaved(kv_cur, kv_cur, 1, self.heads, dk, rope_pos);
            ops.mha(plan.dec_q, d, kv, kv.view(d), 2 * d, plan.dec_att, 1, pos + 1, self.heads, dk, Some(pos));
            ops.matmul(plan.dec_att, &l.self_out, None, plan.dec_x, 1, Act::None, 1.0);

            // Cross-attention against cached encoder K/V.
            ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &l.norm_cross, &self.zero_bias, self.eps);
            ops.matmul(plan.dec_h, &l.cross_q, None, plan.dec_q, 1, Act::None, 0.0);
            let c = plan.cross[li];
            ops.mha(plan.dec_q, d, c, c.view(d), 2 * d, plan.dec_att, 1, t3, self.heads, dk, None);
            ops.matmul(plan.dec_att, &l.cross_out, None, plan.dec_x, 1, Act::None, 1.0);

            // SwiGLU FFN.
            ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &l.norm_ff, &self.zero_bias, self.eps);
            ops.matmul(plan.dec_h, &l.ff_up, Some(&l.ff_up_b), plan.dec_ff2, 1, Act::None, 0.0);
            ops.swiglu(plan.dec_ff2, plan.dec_ff, 1, self.dec_d_ff);
            ops.matmul(plan.dec_ff, &l.ff_down, Some(&l.ff_down_b), plan.dec_x, 1, Act::None, 1.0);
        }

        ops.layer_norm(plan.dec_x, plan.dec_h, 1, d, &self.dec_norm, &self.zero_bias, self.eps);
        ops.matmul(plan.dec_h, &self.embed, None, plan.logits, 1, Act::None, 0.0);
    }

    /// Greedy autoregressive decoding from `bos` until `eos` or `max_tokens`.
    pub fn greedy(&self, ops: &mut dyn Ops, plan: &Plan, t3: usize, max_tokens: usize, host: &mut Vec<f32>) -> Result<Vec<usize>, EngineError> {
        let d = self.d;
        let limit = max_tokens.min(self.max_seq).max(1);
        host.resize(d, 0.0);

        let mut tok = self.bos;
        let mut out: Vec<usize> = Vec::new();
        for pos in 0..limit {
            self.embed_rows.row(tok.min(self.vocab_n - 1), &mut host[..d]);
            ops.upload(plan.dec_x, &host[..d])?;
            self.queue_decode_step(ops, plan, pos, t3);
            let next = ops.argmax(plan.logits, self.vocab_n)?;
            if next == self.eos {
                break;
            }
            out.push(next);
            tok = next;
        }
        Ok(out)
    }

    /// Maximum tokens to generate for a clip of `n_samples` audio samples.
    pub fn max_tokens_for(&self, n_samples: usize) -> usize {
        let secs = n_samples as f64 / self.sample_rate as f64;
        ((secs * 6.5).ceil() as usize).clamp(16, self.max_seq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detokenizes_sentencepiece_and_bytes() {
        let v: Vec<String> = [
            "<unk>", "<s>", "</s>", "\u{2581}Hello", ",", "\u{2581}world", "<0xC3>", "<0xA9>", "<<ST_0>>",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(detokenize(&v, &[1, 3, 4, 5, 6, 7, 8, 2]), "Hello, world\u{e9}");
    }

    #[test]
    fn frontend_lens_match_onnx_formula() {
        // 12 seconds at 16 kHz = 192000 samples.
        let (t1, t2, t3) = frontend_lens(192_000);
        assert_eq!(t1, (192_000 - 127) / 64 + 1);
        assert_eq!(t2, (t1 - 7) / 3 + 1);
        assert_eq!(t3, (t2 - 3) / 2 + 1);
        assert_eq!(frontend_lens(894).2, 0);
        assert_eq!(frontend_lens(895).2, 1);
    }

    #[test]
    fn partial_rope_table_is_identity_on_tail() {
        let tbl = build_rope_table(4, 36, 32, 10_000.0);
        // Position 0: cos = 1, sin = 0 everywhere.
        for e in 0..18 {
            assert!((tbl[e] - 1.0).abs() < 1e-6);
            assert!(tbl[18 + e].abs() < 1e-6);
        }
        // Position 3: tail pairs 16..18 must still be cos=1, sin=0.
        let r3 = &tbl[3 * 36..4 * 36];
        for e in 16..18 {
            assert_eq!(r3[e], 1.0);
            assert_eq!(r3[18 + e], 0.0);
        }
        // Pair 0 at pos 3: cos(3), sin(3).
        assert!((r3[0] - 3.0f32.cos()).abs() < 1e-6);
        assert!((r3[18] - 3.0f32.sin()).abs() < 1e-6);
    }
}
