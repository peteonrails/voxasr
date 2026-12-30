//! Qwen3-ASR (`general.architecture = qwen3_asr`): Whisper 128-mel frontend,
//! chunked 3-layer Conv2d 8x subsampler, windowed AuT Transformer encoder with
//! sinusoidal position embeddings, 2-layer GELU projector, and a pre-RMSNorm
//! Qwen3 GQA LLM decoder with per-head QK-RMSNorm, NeoX RoPE, SwiGLU FFNs,
//! and KV-cached greedy decoding.

use crate::cohere::HostRows;
use crate::cohere_v2::rope_table;
use crate::gguf::{Gguf, TensorSource};
use crate::kernels::f32_to_f16;
use crate::load::{host, key_usize, mat, mat_from, vecw};
use crate::ops::{s2_len, Act, ArenaId, Buf, DType, EngineError, Ops, Weight, WeightSink};
use crate::par::Parallel;
use crate::whisper_mel::{self, Mel, Tables};

const PREFILL_CHUNK: usize = 128;

/// Extra suffix slots reserved in decoder plans for forced-language prompts
/// (`language <Name><asr_text>`, at most 4 tokens).
const LANG_SUFFIX_SLACK: usize = 8;

/// Qwen3-ASR's 30 supported languages: `(iso_code, english_name, bpe_pieces)`.
const LANGUAGES: &[(&str, &str, &[&str])] = &[
    ("zh", "Chinese", &["\u{0120}Chinese"]),
    ("en", "English", &["\u{0120}English"]),
    ("yue", "Cantonese", &["\u{0120}Canton", "ese"]),
    ("ar", "Arabic", &["\u{0120}Arabic"]),
    ("de", "German", &["\u{0120}German"]),
    ("fr", "French", &["\u{0120}French"]),
    ("es", "Spanish", &["\u{0120}Spanish"]),
    ("pt", "Portuguese", &["\u{0120}Portuguese"]),
    ("id", "Indonesian", &["\u{0120}Indonesian"]),
    ("it", "Italian", &["\u{0120}Italian"]),
    ("ko", "Korean", &["\u{0120}Korean"]),
    ("ru", "Russian", &["\u{0120}Russian"]),
    ("th", "Thai", &["\u{0120}Thai"]),
    ("vi", "Vietnamese", &["\u{0120}Vietnamese"]),
    ("ja", "Japanese", &["\u{0120}Japanese"]),
    ("tr", "Turkish", &["\u{0120}Turkish"]),
    ("hi", "Hindi", &["\u{0120}Hindi"]),
    ("ms", "Malay", &["\u{0120}Malay"]),
    ("nl", "Dutch", &["\u{0120}Dutch"]),
    ("sv", "Swedish", &["\u{0120}Swedish"]),
    ("da", "Danish", &["\u{0120}Danish"]),
    ("fi", "Finnish", &["\u{0120}Finnish"]),
    ("pl", "Polish", &["\u{0120}Polish"]),
    ("cs", "Czech", &["\u{0120}Czech"]),
    ("fil", "Filipino", &["\u{0120}Filipino"]),
    ("fa", "Persian", &["\u{0120}Persian"]),
    ("el", "Greek", &["\u{0120}Greek"]),
    ("ro", "Romanian", &["\u{0120}Romanian"]),
    ("hu", "Hungarian", &["\u{0120}Hungarian"]),
    ("mk", "Macedonian", &["\u{0120}Maced", "onian"]),
];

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

fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
    }
    out
}

/// Reorder a Handy/PyTorch 4-D Conv2d kernel `[K_t=3, K_f=3, C_in, C_out]`
/// (GGUF dim order, row-major `[C_out, C_in, K_f, K_t]`) into `voxasr`'s
/// `unfold2d` layout `[C_out, row_w]` with columns `(kt * 3 + kf) * C_in + ci`,
/// zero-padded to a multiple of 8.
fn load_handy_conv2d(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, c_out: usize, c_in: usize, as_f16: bool) -> Result<Weight, String> {
    let dims = [3u64, 3, c_in as u64, c_out as u64];
    g.expect(name, &dims)?;
    let row_w = (9 * c_in).div_ceil(8) * 8;
    let dt = if as_f16 && row_w % 2 == 0 { DType::F16 } else { DType::F32 };
    if let Some(w) = ops.take_cached(c_out, row_w, dt) {
        return Ok(w);
    }
    let raw = host(g, src, name, &dims)?;
    let mut dst = vec![0.0f32; c_out * row_w];
    for co in 0..c_out {
        let drow = &mut dst[co * row_w..(co + 1) * row_w];
        for ci in 0..c_in {
            let sbase = (co * c_in + ci) * 9;
            for kf in 0..3 {
                for kt in 0..3 {
                    drow[(kt * 3 + kf) * c_in + ci] = raw[sbase + kf * 3 + kt];
                }
            }
        }
    }
    if dt == DType::F16 {
        let bytes = f32_to_f16_bytes(&dst);
        ops.weight_f16(&[&bytes], c_out, row_w).map_err(|e| format!("{}: {}", name, e))
    } else {
        ops.weight_f32(&dst, c_out, row_w).map_err(|e| format!("{}: {}", name, e))
    }
}

/// Reorder a Handy/PyTorch `enc.conv_out.weight` from input column layout
/// `(channel, freq)` to `unfold2d`'s `(freq, channel)` layout.
fn load_handy_conv_out(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, enc_d: usize, ds_hidden: usize, f3: usize) -> Result<Weight, String> {
    let conv_out_in = f3 * ds_hidden;
    let dims = [conv_out_in as u64, enc_d as u64];
    g.expect(name, &dims)?;
    let dt = if conv_out_in % 2 == 0 { DType::F16 } else { DType::F32 };
    if let Some(w) = ops.take_cached(enc_d, conv_out_in, dt) {
        return Ok(w);
    }
    let raw = host(g, src, name, &dims)?;
    let mut dst = vec![0.0f32; enc_d * conv_out_in];
    for o in 0..enc_d {
        let srow = &raw[o * conv_out_in..(o + 1) * conv_out_in];
        let drow = &mut dst[o * conv_out_in..(o + 1) * conv_out_in];
        for ch in 0..ds_hidden {
            for f in 0..f3 {
                drow[f * ds_hidden + ch] = srow[ch * f3 + f];
            }
        }
    }
    if dt == DType::F16 {
        let bytes = f32_to_f16_bytes(&dst);
        ops.weight_f16(&[&bytes], enc_d, conv_out_in).map_err(|e| format!("{}: {}", name, e))
    } else {
        ops.weight_f32(&dst, enc_d, conv_out_in).map_err(|e| format!("{}: {}", name, e))
    }
}

/// Concatenate three 1-D F32 bias tensors (Q, K, V) into one `[3 * n]` vector.
fn cat_bias3(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, nq: &str, nk: &str, nv: &str, n: usize, label: &str) -> Result<Weight, String> {
    let dims = [n as u64];
    g.expect(nq, &dims)?;
    g.expect(nk, &dims)?;
    g.expect(nv, &dims)?;
    if let Some(w) = ops.take_cached(1, 3 * n, DType::F32) {
        return Ok(w);
    }
    let mut all = Vec::with_capacity(3 * n);
    all.extend_from_slice(&host(g, src, nq, &dims)?);
    all.extend_from_slice(&host(g, src, nk, &dims)?);
    all.extend_from_slice(&host(g, src, nv, &dims)?);
    ops.weight_f32(&all, 1, 3 * n).map_err(|e| format!("{}: {}", label, e))
}

fn find_token(vocab: &[String], piece: &str) -> Result<usize, String> {
    vocab.iter().position(|t| t == piece).ok_or_else(|| format!("missing token '{}' in tokenizer.ggml.tokens", piece))
}

fn derive_handy_prompt(g: &Gguf, vocab: &[String]) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>, usize), String> {
    let check_id = |id: usize, name: &str| -> Result<usize, String> {
        if id < vocab.len() {
            Ok(id)
        } else {
            Err(format!("token id {} for {} out of range (vocab {})", id, name, vocab.len()))
        }
    };
    let im_start = find_token(vocab, "<|im_start|>")?;
    let im_end = match g.get_u64("tokenizer.ggml.eos_token_id") {
        Ok(id) => check_id(id as usize, "tokenizer.ggml.eos_token_id")?,
        Err(_) => find_token(vocab, "<|im_end|>")?,
    };
    let endoftext = find_token(vocab, "<|endoftext|>")?;
    let audio_start = match g.get_u64("stt.qwen3_asr.audio_start_token_id") {
        Ok(id) => check_id(id as usize, "stt.qwen3_asr.audio_start_token_id")?,
        Err(_) => find_token(vocab, "<|audio_start|>")?,
    };
    let audio_end = match g.get_u64("stt.qwen3_asr.audio_end_token_id") {
        Ok(id) => check_id(id as usize, "stt.qwen3_asr.audio_end_token_id")?,
        Err(_) => find_token(vocab, "<|audio_end|>")?,
    };
    let asr_text_id = find_token(vocab, "<asr_text>")?;
    let nl = find_token(vocab, "\u{010a}")?;
    let sys_tok = find_token(vocab, "system")?;
    let usr_tok = find_token(vocab, "user")?;
    let asst_tok = find_token(vocab, "assistant")?;

    let prefix_ids = vec![im_start, sys_tok, nl, im_end, nl, im_start, usr_tok, nl, audio_start];
    let suffix_ids = vec![audio_end, im_end, nl, im_start, asst_tok, nl];
    let mut eos_ids = vec![im_end];
    if endoftext != im_end {
        eos_ids.push(endoftext);
    }
    Ok((prefix_ids, suffix_ids, eos_ids, asr_text_id))
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<Qwen3Asr, String> {
    let arch = g.get_str("general.architecture")?;
    if arch != "qwen3_asr" {
        return Err(String::from("not a qwen3_asr model"));
    }
    let handy = g.get("qwen3_asr.encoder.d_model").is_none() && g.get("stt.qwen3_asr.encoder.d_model").is_some();
    let k = |s: &str| {
        if handy {
            key_usize(g, &format!("stt.qwen3_asr.{}", s))
        } else {
            key_usize(g, &format!("qwen3_asr.{}", s))
        }
    };

    let sample_rate = if handy { key_usize(g, "stt.frontend.sample_rate") } else { k("audio.sample_rate") }.unwrap_or(16000);
    let n_fft = if handy { key_usize(g, "stt.frontend.n_fft") } else { k("audio.n_fft") }.unwrap_or(400);
    let hop_length = if handy { key_usize(g, "stt.frontend.hop_length") } else { k("audio.hop_length") }.unwrap_or(160);
    let n_mels = if handy {
        key_usize(g, "stt.frontend.num_mels").or_else(|_| k("encoder.num_mel_bins"))
    } else {
        k("audio.num_mel_bins")
    }
    .unwrap_or(128);
    let n_bins = n_fft / 2 + 1;
    let mel_filters = host(g, src, "frontend.mel_filterbank", &[n_bins as u64, n_mels as u64])?;

    let enc_d = k("encoder.d_model")?;
    let enc_n_layers = k("encoder.n_layers")?;
    let enc_heads = k("encoder.n_heads")?;
    let enc_d_ff = if handy { k("encoder.ffn_dim") } else { k("encoder.d_ff") }?;
    let ds_hidden = if handy { k("encoder.downsample_hidden") } else { k("encoder.downsample_hidden_size") }?;
    let enc_out_dim = k("encoder.output_dim")?;
    let n_window = k("encoder.n_window").unwrap_or(50);
    let n_window_infer = k("encoder.n_window_infer").unwrap_or(800);
    let max_source_pos = k("encoder.max_source_positions").unwrap_or(1500);
    let enc_eps = g
        .get_f64(if handy { "stt.qwen3_asr.encoder.layer_norm_eps" } else { "qwen3_asr.encoder.layer_norm_eps" })
        .unwrap_or(1e-5) as f32;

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
    let dec_eps = g
        .get_f64(if handy { "stt.qwen3_asr.decoder.rms_norm_eps" } else { "qwen3_asr.decoder.rms_norm_eps" })
        .unwrap_or(1e-6) as f32;
    let rope_theta = g
        .get_f64(if handy { "stt.qwen3_asr.decoder.rope_theta" } else { "qwen3_asr.decoder.rope_theta" })
        .unwrap_or(1_000_000.0);
    let vocab_n = k("decoder.vocab_size")?;
    let tied = g
        .get_bool(if handy { "stt.qwen3_asr.decoder.tie_word_embeddings" } else { "qwen3_asr.decoder.tied_embeddings" })
        .unwrap_or(true);

    if enc_out_dim != d || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
        return Err(String::from("bad qwen3_asr decoder hyperparameters"));
    }

    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    if vocab.len() != vocab_n {
        return Err(format!("vocab length {} != vocab_size {}", vocab.len(), vocab_n));
    }

    let (prefix_ids, suffix_ids, eos_ids, asr_text_id) = if handy {
        derive_handy_prompt(g, &vocab)?
    } else {
        let prefix_ids: Vec<usize> = g.get_ints("qwen3_asr.prompt.prefix_ids")?.into_iter().map(|v| v as usize).collect();
        let suffix_ids: Vec<usize> = g.get_ints("qwen3_asr.prompt.suffix_ids")?.into_iter().map(|v| v as usize).collect();
        let eos_ids: Vec<usize> = g.get_ints("qwen3_asr.prompt.eos_ids")?.into_iter().map(|v| v as usize).collect();
        let asr_text_id = k("prompt.asr_text_id")?;
        (prefix_ids, suffix_ids, eos_ids, asr_text_id)
    };

    // Encoder conv2d stem
    let f3 = s2_len(s2_len(s2_len(n_mels)));
    let ds64 = ds_hidden as u64;
    let conv_in_2 = (9 * ds_hidden).div_ceil(8) * 8;
    let conv_out_in = f3 * ds_hidden;
    let enc_d64 = enc_d as u64;
    let (conv1_w, conv1_b, conv2_w, conv2_b, conv3_w, conv3_b, conv_out_w) = if handy {
        (
            load_handy_conv2d(g, src, ops, "enc.conv.0.weight", ds_hidden, 1, false)?,
            vecw(g, src, ops, "enc.conv.0.bias", ds_hidden)?,
            load_handy_conv2d(g, src, ops, "enc.conv.1.weight", ds_hidden, ds_hidden, true)?,
            vecw(g, src, ops, "enc.conv.1.bias", ds_hidden)?,
            load_handy_conv2d(g, src, ops, "enc.conv.2.weight", ds_hidden, ds_hidden, true)?,
            vecw(g, src, ops, "enc.conv.2.bias", ds_hidden)?,
            load_handy_conv_out(g, src, ops, "enc.conv_out.weight", enc_d, ds_hidden, f3)?,
        )
    } else {
        (
            mat(g, src, ops, "enc.conv1.weight", &[16, ds64], ds_hidden, 16)?,
            vecw(g, src, ops, "enc.conv1.bias", ds_hidden)?,
            mat(g, src, ops, "enc.conv2.weight", &[conv_in_2 as u64, ds64], ds_hidden, conv_in_2)?,
            vecw(g, src, ops, "enc.conv2.bias", ds_hidden)?,
            mat(g, src, ops, "enc.conv3.weight", &[conv_in_2 as u64, ds64], ds_hidden, conv_in_2)?,
            vecw(g, src, ops, "enc.conv3.bias", ds_hidden)?,
            mat(g, src, ops, "enc.conv_out.weight", &[conv_out_in as u64, enc_d64], enc_d, conv_out_in)?,
        )
    };

    // Encoder Transformer layers
    let mut enc_layers = Vec::with_capacity(enc_n_layers);
    for i in 0..enc_n_layers {
        let layer = if handy {
            let p = |s: &str| format!("enc.blocks.{}.{}", i, s);
            let qi = g.expect(&p("attn.q.weight"), &[enc_d64, enc_d64])?;
            let ki = g.expect(&p("attn.k.weight"), &[enc_d64, enc_d64])?;
            let vi = g.expect(&p("attn.v.weight"), &[enc_d64, enc_d64])?;
            EncLayer {
                attn_ln_w: vecw(g, src, ops, &p("norm_attn.weight"), enc_d)?,
                attn_ln_b: vecw(g, src, ops, &p("norm_attn.bias"), enc_d)?,
                attn_qkv: mat_from(g, src, ops, &p("attn.qkv.weight"), &[qi, ki, vi], 3 * enc_d, enc_d)?,
                attn_qkv_b: cat_bias3(g, src, ops, &p("attn.q.bias"), &p("attn.k.bias"), &p("attn.v.bias"), enc_d, &p("attn.qkv.bias"))?,
                attn_out: mat(g, src, ops, &p("attn.out.weight"), &[enc_d64, enc_d64], enc_d, enc_d)?,
                attn_out_b: vecw(g, src, ops, &p("attn.out.bias"), enc_d)?,
                ffn_ln_w: vecw(g, src, ops, &p("norm_ffn.weight"), enc_d)?,
                ffn_ln_b: vecw(g, src, ops, &p("norm_ffn.bias"), enc_d)?,
                ffn_fc1: mat(g, src, ops, &p("ffn.fc1.weight"), &[enc_d64, enc_d_ff as u64], enc_d_ff, enc_d)?,
                ffn_fc1_b: vecw(g, src, ops, &p("ffn.fc1.bias"), enc_d_ff)?,
                ffn_fc2: mat(g, src, ops, &p("ffn.fc2.weight"), &[enc_d_ff as u64, enc_d64], enc_d, enc_d_ff)?,
                ffn_fc2_b: vecw(g, src, ops, &p("ffn.fc2.bias"), enc_d)?,
            }
        } else {
            let p = |s: &str| format!("enc.blk.{}.{}", i, s);
            EncLayer {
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
            }
        };
        enc_layers.push(layer);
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
    let embed_name = if handy { "dec.token_embd.weight" } else { "dec.embed.weight" };
    let embed_rows = HostRows::from_gguf(g, src, embed_name, vocab_n, d)?;
    let lm_head = if tied {
        mat(g, src, ops, embed_name, &[d64, v64], vocab_n, d)?
    } else if handy && g.find("dec.output.weight").is_ok() {
        mat(g, src, ops, "dec.output.weight", &[d64, v64], vocab_n, d)?
    } else {
        mat(g, src, ops, "dec.lm_head.weight", &[d64, v64], vocab_n, d)?
    };
    let dec_norm = vecw(g, src, ops, if handy { "dec.output_norm.weight" } else { "dec.norm.weight" }, d)?;

    let mut dec_layers = Vec::with_capacity(dec_n_layers);
    for i in 0..dec_n_layers {
        let layer = if handy {
            let p = |s: &str| format!("dec.blocks.{}.{}", i, s);
            let gi = g.expect(&p("ffn.gate.weight"), &[d64, d_ff as u64])?;
            let ui = g.expect(&p("ffn.up.weight"), &[d64, d_ff as u64])?;
            DecLayer {
                attn_norm: vecw(g, src, ops, &p("norm_attn.weight"), d)?,
                q: mat(g, src, ops, &p("attn.q.weight"), &[d64, q_dim as u64], q_dim, d)?,
                k: mat(g, src, ops, &p("attn.k.weight"), &[d64, kv_dim as u64], kv_dim, d)?,
                v: mat(g, src, ops, &p("attn.v.weight"), &[d64, kv_dim as u64], kv_dim, d)?,
                o: mat(g, src, ops, &p("attn.o.weight"), &[q_dim as u64, d64], d, q_dim)?,
                q_norm: vecw(g, src, ops, &p("attn.q_norm.weight"), dk)?,
                k_norm: vecw(g, src, ops, &p("attn.k_norm.weight"), dk)?,
                ffn_norm: vecw(g, src, ops, &p("norm_ffn.weight"), d)?,
                ffn_gate_up: mat_from(g, src, ops, &p("ffn.gate_up.weight"), &[gi, ui], 2 * d_ff, d)?,
                ffn_down: mat(g, src, ops, &p("ffn.down.weight"), &[d_ff as u64, d64], d, d_ff)?,
            }
        } else {
            let p = |s: &str| format!("dec.blk.{}.{}", i, s);
            DecLayer {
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
            }
        };
        dec_layers.push(layer);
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

    /// Prompt suffix tokens after audio embeddings for `language`:
    /// `None`, `""` or `"auto"` uses automatic language detection; an ISO
    /// code (e.g. `"en"`, `"zh"`, `"yue"`, `"ja"`) or language name forces
    /// `language <Name><asr_text>` in the assistant prefix.
    pub fn suffix_tokens(&self, language: Option<&str>) -> Result<Vec<usize>, String> {
        let mut out = self.suffix_ids.clone();
        let Some(raw) = language.map(str::trim).filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto")) else {
            return Ok(out);
        };
        let norm = raw.to_ascii_lowercase().replace('_', "-");
        let canonical = match norm.as_str() {
            "zh-hk" | "zh-yue" => "yue",
            "cmn" => "zh",
            "tl" => "fil",
            other => other,
        };
        let entry = LANGUAGES
            .iter()
            .find(|&&(code, name, _)| code == canonical || name.eq_ignore_ascii_case(canonical))
            .or_else(|| {
                let base = canonical.split('-').next()?;
                LANGUAGES.iter().find(|&&(code, _, _)| code == base)
            });
        let Some(&(_, _, pieces)) = entry else {
            return Err(format!("unsupported language '{}' for Qwen3-ASR", raw));
        };
        out.push(find_token(&self.vocab, "language")?);
        for &piece in pieces {
            out.push(find_token(&self.vocab, piece)?);
        }
        out.push(self.asr_text_id);
        Ok(out)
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
        let cap_seq = self.prefix_ids.len() + cap_t + self.suffix_ids.len() + LANG_SUFFIX_SLACK + self.max_new_tokens(cap_t);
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

    /// Run KV-cached greedy decoding given `[t_enc][d]` audio embeddings with
    /// the model's default (auto-detect) suffix prompt.
    pub fn decode(&self, ops: &mut dyn Ops, plan: &Plan, t_enc: usize, audio_emb: &[f32]) -> Result<Vec<usize>, EngineError> {
        self.decode_with_suffix(ops, plan, t_enc, audio_emb, &self.suffix_ids)
    }

    /// Run KV-cached greedy decoding given `[t_enc][d]` audio embeddings and an
    /// explicit prompt suffix (from [`Qwen3Asr::suffix_tokens`]).
    pub fn decode_with_suffix(&self, ops: &mut dyn Ops, plan: &Plan, t_enc: usize, audio_emb: &[f32], suffix_ids: &[usize]) -> Result<Vec<usize>, EngineError> {
        let d = self.d;
        let p_pre = self.prefix_ids.len();
        let p_suf = suffix_ids.len();
        let total_prefill = p_pre + t_enc + p_suf;
        let max_new = self.max_new_tokens(t_enc);
        if total_prefill + max_new > plan.cap_seq {
            return Err(EngineError::Failed(String::from("sequence exceeds qwen3_asr decoder plan")));
        }

        // Assemble [prefix_emb; audio_emb; suffix_emb]
        let mut prefill = vec![0.0f32; total_prefill * d];
        self.embed(&self.prefix_ids, &mut prefill[..p_pre * d]);
        prefill[p_pre * d..(p_pre + t_enc) * d].copy_from_slice(&audio_emb[..t_enc * d]);
        self.embed(suffix_ids, &mut prefill[(p_pre + t_enc) * d..]);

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
        fn kv_bool(&mut self, k: &str, v: bool) {
            self.kvs.push((k.to_string(), 7, vec![u8::from(v)]));
        }
        fn kv_u32_arr(&mut self, k: &str, vals: &[u32]) {
            let mut b = Vec::new();
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            self.kvs.push((k.to_string(), 9, b));
        }
        fn kv_str_arr(&mut self, k: &str, vals: &[String]) {
            let mut b = Vec::new();
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for s in vals {
                b.extend_from_slice(&(s.len() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
            }
            self.kvs.push((k.to_string(), 9, b));
        }
        fn add_f32(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for &x in data {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), crate::gguf::TYPE_F32, bytes));
        }
        fn add_q8_0(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            let bytes = crate::selftest::to_q8_0_bytes(data);
            self.tensors.push((name.to_string(), dims.to_vec(), crate::gguf::TYPE_Q8_0, bytes));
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

    fn synthetic_vocab() -> Vec<String> {
        let mut vocab = vec![
            String::from("<|im_start|>"),
            String::from("<|im_end|>"),
            String::from("<|endoftext|>"),
            String::from("<|audio_start|>"),
            String::from("<|audio_end|>"),
            String::from("<asr_text>"),
            String::from("\u{010a}"),
            String::from("system"),
            String::from("user"),
            String::from("assistant"),
            String::from("language"),
            String::from("\u{0120}English"),
            String::from("\u{0120}Chinese"),
            String::from("\u{0120}Japanese"),
            String::from("\u{0120}Canton"),
            String::from("ese"),
            String::from("\u{0120}Maced"),
            String::from("onian"),
            String::from("\u{0120}Filipino"),
            String::from("Hello"),
        ];
        while vocab.len() < 32 {
            vocab.push(format!("tok{}", vocab.len()));
        }
        vocab
    }

    fn make_synthetic_pair() -> (Vec<u8>, Vec<u8>) {
        // Tiny valid Qwen3-ASR dimensions (multiples of 32 for Q8_0 matrices)
        let n_mels = 16usize;
        let n_fft = 16usize;
        let n_bins = n_fft / 2 + 1;
        let ds = 8usize;
        let enc_d = 32usize;
        let enc_heads = 2usize;
        let enc_d_ff = 64usize;
        let d = 32usize;
        let d_ff = 64usize;
        let dec_heads = 2usize;
        let dec_kv_heads = 1usize;
        let dk = 16usize;
        let vocab = synthetic_vocab();
        let vocab_n = vocab.len();
        let f3 = s2_len(s2_len(s2_len(n_mels)));
        let conv_out_in = f3 * ds;
        let conv_in_2 = (9 * ds).div_ceil(8) * 8;

        let mut rng = crate::selftest::Rng::new(42);
        let mel_fb = rng.fill(n_mels * n_bins, 0.2);
        let c1_raw = rng.fill(ds * 9, 0.2);
        let c1_b = rng.fill(ds, 0.1);
        let c2_raw = rng.fill(ds * ds * 9, 0.1);
        let c2_b = rng.fill(ds, 0.1);
        let c3_raw = rng.fill(ds * ds * 9, 0.1);
        let c3_b = rng.fill(ds, 0.1);
        let conv_out_cf = rng.fill(enc_d * conv_out_in, 0.1);

        let reorder_conv = |raw: &[f32], c_out: usize, c_in: usize| -> Vec<f32> {
            let row_w = (9 * c_in).div_ceil(8) * 8;
            let mut dst = vec![0.0f32; c_out * row_w];
            for co in 0..c_out {
                for ci in 0..c_in {
                    for kf in 0..3 {
                        for kt in 0..3 {
                            dst[co * row_w + (kt * 3 + kf) * c_in + ci] = raw[(co * c_in + ci) * 9 + kf * 3 + kt];
                        }
                    }
                }
            }
            dst
        };
        let mut conv_out_fc = vec![0.0f32; enc_d * conv_out_in];
        for o in 0..enc_d {
            for ch in 0..ds {
                for f in 0..f3 {
                    conv_out_fc[o * conv_out_in + f * ds + ch] = conv_out_cf[o * conv_out_in + ch * f3 + f];
                }
            }
        }

        let enc_attn_ln_w = vec![1.0f32; enc_d];
        let enc_attn_ln_b = rng.fill(enc_d, 0.05);
        let enc_q_w = rng.fill(enc_d * enc_d, 0.1);
        let enc_k_w = rng.fill(enc_d * enc_d, 0.1);
        let enc_v_w = rng.fill(enc_d * enc_d, 0.1);
        let enc_q_b = rng.fill(enc_d, 0.05);
        let enc_k_b = rng.fill(enc_d, 0.05);
        let enc_v_b = rng.fill(enc_d, 0.05);
        let mut enc_qkv_w = Vec::new();
        enc_qkv_w.extend_from_slice(&enc_q_w);
        enc_qkv_w.extend_from_slice(&enc_k_w);
        enc_qkv_w.extend_from_slice(&enc_v_w);
        let mut enc_qkv_b = Vec::new();
        enc_qkv_b.extend_from_slice(&enc_q_b);
        enc_qkv_b.extend_from_slice(&enc_k_b);
        enc_qkv_b.extend_from_slice(&enc_v_b);
        let enc_out_w = rng.fill(enc_d * enc_d, 0.1);
        let enc_out_b = rng.fill(enc_d, 0.05);
        let enc_ffn_ln_w = vec![1.0f32; enc_d];
        let enc_ffn_ln_b = rng.fill(enc_d, 0.05);
        let enc_fc1_w = rng.fill(enc_d_ff * enc_d, 0.1);
        let enc_fc1_b = rng.fill(enc_d_ff, 0.05);
        let enc_fc2_w = rng.fill(enc_d * enc_d_ff, 0.1);
        let enc_fc2_b = rng.fill(enc_d, 0.05);
        let ln_post_w = vec![1.0f32; enc_d];
        let ln_post_b = rng.fill(enc_d, 0.05);
        let proj1_w = rng.fill(enc_d * enc_d, 0.1);
        let proj1_b = rng.fill(enc_d, 0.05);
        let proj2_w = rng.fill(d * enc_d, 0.1);
        let proj2_b = rng.fill(d, 0.05);

        let embed_w = rng.fill(vocab_n * d, 0.1);
        let dec_norm_w = vec![1.0f32; d];
        let dec_attn_norm = vec![1.0f32; d];
        let dec_q_w = rng.fill((dec_heads * dk) * d, 0.1);
        let dec_k_w = rng.fill((dec_kv_heads * dk) * d, 0.1);
        let dec_v_w = rng.fill((dec_kv_heads * dk) * d, 0.1);
        let dec_o_w = rng.fill(d * (dec_heads * dk), 0.1);
        let dec_q_norm = vec![1.0f32; dk];
        let dec_k_norm = vec![1.0f32; dk];
        let dec_ffn_norm = vec![1.0f32; d];
        let dec_gate_w = rng.fill(d_ff * d, 0.1);
        let dec_up_w = rng.fill(d_ff * d, 0.1);
        let mut dec_gate_up_w = Vec::new();
        dec_gate_up_w.extend_from_slice(&dec_gate_w);
        dec_gate_up_w.extend_from_slice(&dec_up_w);
        let dec_down_w = rng.fill(d * d_ff, 0.1);

        // Native GGUF
        let mut nat = GgufBuilder::new();
        nat.kv_str("general.architecture", "qwen3_asr");
        nat.kv_u32("qwen3_asr.audio.sample_rate", 16000);
        nat.kv_u32("qwen3_asr.audio.n_fft", n_fft as u32);
        nat.kv_u32("qwen3_asr.audio.hop_length", 160);
        nat.kv_u32("qwen3_asr.audio.num_mel_bins", n_mels as u32);
        nat.kv_u32("qwen3_asr.encoder.d_model", enc_d as u32);
        nat.kv_u32("qwen3_asr.encoder.n_layers", 1);
        nat.kv_u32("qwen3_asr.encoder.n_heads", enc_heads as u32);
        nat.kv_u32("qwen3_asr.encoder.d_ff", enc_d_ff as u32);
        nat.kv_u32("qwen3_asr.encoder.downsample_hidden_size", ds as u32);
        nat.kv_u32("qwen3_asr.encoder.output_dim", d as u32);
        nat.kv_u32("qwen3_asr.encoder.n_window", 50);
        nat.kv_u32("qwen3_asr.encoder.n_window_infer", 800);
        nat.kv_u32("qwen3_asr.encoder.max_source_positions", 1500);
        nat.kv_f32("qwen3_asr.encoder.layer_norm_eps", 1e-5);
        nat.kv_u32("qwen3_asr.decoder.hidden_size", d as u32);
        nat.kv_u32("qwen3_asr.decoder.intermediate_size", d_ff as u32);
        nat.kv_u32("qwen3_asr.decoder.n_layers", 1);
        nat.kv_u32("qwen3_asr.decoder.n_heads", dec_heads as u32);
        nat.kv_u32("qwen3_asr.decoder.n_kv_heads", dec_kv_heads as u32);
        nat.kv_u32("qwen3_asr.decoder.head_dim", dk as u32);
        nat.kv_f32("qwen3_asr.decoder.rms_norm_eps", 1e-6);
        nat.kv_f32("qwen3_asr.decoder.rope_theta", 1_000_000.0);
        nat.kv_u32("qwen3_asr.decoder.vocab_size", vocab_n as u32);
        nat.kv_bool("qwen3_asr.decoder.tied_embeddings", true);
        nat.kv_u32_arr("qwen3_asr.prompt.prefix_ids", &[0, 7, 6, 1, 6, 0, 8, 6, 3]);
        nat.kv_u32_arr("qwen3_asr.prompt.suffix_ids", &[4, 1, 6, 0, 9, 6]);
        nat.kv_u32_arr("qwen3_asr.prompt.eos_ids", &[1, 2]);
        nat.kv_u32("qwen3_asr.prompt.asr_text_id", 5);
        nat.kv_str_arr("tokenizer.ggml.tokens", &vocab);
        nat.add_f32("frontend.mel_filterbank", &[n_bins as u64, n_mels as u64], &mel_fb);
        nat.add_f32("enc.conv1.weight", &[16, ds as u64], &reorder_conv(&c1_raw, ds, 1));
        nat.add_f32("enc.conv1.bias", &[ds as u64], &c1_b);
        nat.add_f32("enc.conv2.weight", &[conv_in_2 as u64, ds as u64], &reorder_conv(&c2_raw, ds, ds));
        nat.add_f32("enc.conv2.bias", &[ds as u64], &c2_b);
        nat.add_f32("enc.conv3.weight", &[conv_in_2 as u64, ds as u64], &reorder_conv(&c3_raw, ds, ds));
        nat.add_f32("enc.conv3.bias", &[ds as u64], &c3_b);
        nat.add_f32("enc.conv_out.weight", &[conv_out_in as u64, enc_d as u64], &conv_out_fc);
        nat.add_f32("enc.blk.0.attn_ln.weight", &[enc_d as u64], &enc_attn_ln_w);
        nat.add_f32("enc.blk.0.attn_ln.bias", &[enc_d as u64], &enc_attn_ln_b);
        nat.add_q8_0("enc.blk.0.attn_qkv.weight", &[enc_d as u64, (3 * enc_d) as u64], &enc_qkv_w);
        nat.add_f32("enc.blk.0.attn_qkv.bias", &[(3 * enc_d) as u64], &enc_qkv_b);
        nat.add_q8_0("enc.blk.0.attn_out.weight", &[enc_d as u64, enc_d as u64], &enc_out_w);
        nat.add_f32("enc.blk.0.attn_out.bias", &[enc_d as u64], &enc_out_b);
        nat.add_f32("enc.blk.0.ffn_ln.weight", &[enc_d as u64], &enc_ffn_ln_w);
        nat.add_f32("enc.blk.0.ffn_ln.bias", &[enc_d as u64], &enc_ffn_ln_b);
        nat.add_q8_0("enc.blk.0.ffn_fc1.weight", &[enc_d as u64, enc_d_ff as u64], &enc_fc1_w);
        nat.add_f32("enc.blk.0.ffn_fc1.bias", &[enc_d_ff as u64], &enc_fc1_b);
        nat.add_q8_0("enc.blk.0.ffn_fc2.weight", &[enc_d_ff as u64, enc_d as u64], &enc_fc2_w);
        nat.add_f32("enc.blk.0.ffn_fc2.bias", &[enc_d as u64], &enc_fc2_b);
        nat.add_f32("enc.ln_post.weight", &[enc_d as u64], &ln_post_w);
        nat.add_f32("enc.ln_post.bias", &[enc_d as u64], &ln_post_b);
        nat.add_q8_0("enc.proj1.weight", &[enc_d as u64, enc_d as u64], &proj1_w);
        nat.add_f32("enc.proj1.bias", &[enc_d as u64], &proj1_b);
        nat.add_q8_0("enc.proj2.weight", &[enc_d as u64, d as u64], &proj2_w);
        nat.add_f32("enc.proj2.bias", &[d as u64], &proj2_b);
        nat.add_q8_0("dec.embed.weight", &[d as u64, vocab_n as u64], &embed_w);
        nat.add_f32("dec.norm.weight", &[d as u64], &dec_norm_w);
        nat.add_f32("dec.blk.0.attn_norm.weight", &[d as u64], &dec_attn_norm);
        nat.add_q8_0("dec.blk.0.attn_q.weight", &[d as u64, (dec_heads * dk) as u64], &dec_q_w);
        nat.add_q8_0("dec.blk.0.attn_k.weight", &[d as u64, (dec_kv_heads * dk) as u64], &dec_k_w);
        nat.add_q8_0("dec.blk.0.attn_v.weight", &[d as u64, (dec_kv_heads * dk) as u64], &dec_v_w);
        nat.add_q8_0("dec.blk.0.attn_o.weight", &[(dec_heads * dk) as u64, d as u64], &dec_o_w);
        nat.add_f32("dec.blk.0.attn_q_norm.weight", &[dk as u64], &dec_q_norm);
        nat.add_f32("dec.blk.0.attn_k_norm.weight", &[dk as u64], &dec_k_norm);
        nat.add_f32("dec.blk.0.ffn_norm.weight", &[d as u64], &dec_ffn_norm);
        nat.add_q8_0("dec.blk.0.ffn_gate_up.weight", &[d as u64, (2 * d_ff) as u64], &dec_gate_up_w);
        nat.add_q8_0("dec.blk.0.ffn_down.weight", &[d_ff as u64, d as u64], &dec_down_w);

        // Handy GGUF
        let mut h = GgufBuilder::new();
        h.kv_str("general.architecture", "qwen3_asr");
        h.kv_u32("stt.frontend.sample_rate", 16000);
        h.kv_u32("stt.frontend.n_fft", n_fft as u32);
        h.kv_u32("stt.frontend.hop_length", 160);
        h.kv_u32("stt.frontend.num_mels", n_mels as u32);
        h.kv_u32("stt.qwen3_asr.encoder.d_model", enc_d as u32);
        h.kv_u32("stt.qwen3_asr.encoder.n_layers", 1);
        h.kv_u32("stt.qwen3_asr.encoder.n_heads", enc_heads as u32);
        h.kv_u32("stt.qwen3_asr.encoder.ffn_dim", enc_d_ff as u32);
        h.kv_u32("stt.qwen3_asr.encoder.num_mel_bins", n_mels as u32);
        h.kv_u32("stt.qwen3_asr.encoder.downsample_hidden", ds as u32);
        h.kv_u32("stt.qwen3_asr.encoder.output_dim", d as u32);
        h.kv_u32("stt.qwen3_asr.encoder.n_window", 50);
        h.kv_u32("stt.qwen3_asr.encoder.n_window_infer", 800);
        h.kv_u32("stt.qwen3_asr.encoder.max_source_positions", 1500);
        h.kv_u32("stt.qwen3_asr.decoder.hidden_size", d as u32);
        h.kv_u32("stt.qwen3_asr.decoder.intermediate_size", d_ff as u32);
        h.kv_u32("stt.qwen3_asr.decoder.n_layers", 1);
        h.kv_u32("stt.qwen3_asr.decoder.n_heads", dec_heads as u32);
        h.kv_u32("stt.qwen3_asr.decoder.n_kv_heads", dec_kv_heads as u32);
        h.kv_u32("stt.qwen3_asr.decoder.head_dim", dk as u32);
        h.kv_f32("stt.qwen3_asr.decoder.rms_norm_eps", 1e-6);
        h.kv_f32("stt.qwen3_asr.decoder.rope_theta", 1_000_000.0);
        h.kv_u32("stt.qwen3_asr.decoder.vocab_size", vocab_n as u32);
        h.kv_bool("stt.qwen3_asr.decoder.tie_word_embeddings", true);
        h.kv_u32("stt.qwen3_asr.audio_start_token_id", 3);
        h.kv_u32("stt.qwen3_asr.audio_end_token_id", 4);
        h.kv_u32("tokenizer.ggml.eos_token_id", 1);
        h.kv_str_arr("tokenizer.ggml.tokens", &vocab);
        h.add_f32("frontend.mel_filterbank", &[n_bins as u64, n_mels as u64], &mel_fb);
        h.add_f32("enc.conv.0.weight", &[3, 3, 1, ds as u64], &c1_raw);
        h.add_f32("enc.conv.0.bias", &[ds as u64], &c1_b);
        h.add_f32("enc.conv.1.weight", &[3, 3, ds as u64, ds as u64], &c2_raw);
        h.add_f32("enc.conv.1.bias", &[ds as u64], &c2_b);
        h.add_f32("enc.conv.2.weight", &[3, 3, ds as u64, ds as u64], &c3_raw);
        h.add_f32("enc.conv.2.bias", &[ds as u64], &c3_b);
        h.add_f32("enc.conv_out.weight", &[conv_out_in as u64, enc_d as u64], &conv_out_cf);
        h.add_f32("enc.blocks.0.norm_attn.weight", &[enc_d as u64], &enc_attn_ln_w);
        h.add_f32("enc.blocks.0.norm_attn.bias", &[enc_d as u64], &enc_attn_ln_b);
        h.add_q8_0("enc.blocks.0.attn.q.weight", &[enc_d as u64, enc_d as u64], &enc_q_w);
        h.add_f32("enc.blocks.0.attn.q.bias", &[enc_d as u64], &enc_q_b);
        h.add_q8_0("enc.blocks.0.attn.k.weight", &[enc_d as u64, enc_d as u64], &enc_k_w);
        h.add_f32("enc.blocks.0.attn.k.bias", &[enc_d as u64], &enc_k_b);
        h.add_q8_0("enc.blocks.0.attn.v.weight", &[enc_d as u64, enc_d as u64], &enc_v_w);
        h.add_f32("enc.blocks.0.attn.v.bias", &[enc_d as u64], &enc_v_b);
        h.add_q8_0("enc.blocks.0.attn.out.weight", &[enc_d as u64, enc_d as u64], &enc_out_w);
        h.add_f32("enc.blocks.0.attn.out.bias", &[enc_d as u64], &enc_out_b);
        h.add_f32("enc.blocks.0.norm_ffn.weight", &[enc_d as u64], &enc_ffn_ln_w);
        h.add_f32("enc.blocks.0.norm_ffn.bias", &[enc_d as u64], &enc_ffn_ln_b);
        h.add_q8_0("enc.blocks.0.ffn.fc1.weight", &[enc_d as u64, enc_d_ff as u64], &enc_fc1_w);
        h.add_f32("enc.blocks.0.ffn.fc1.bias", &[enc_d_ff as u64], &enc_fc1_b);
        h.add_q8_0("enc.blocks.0.ffn.fc2.weight", &[enc_d_ff as u64, enc_d as u64], &enc_fc2_w);
        h.add_f32("enc.blocks.0.ffn.fc2.bias", &[enc_d as u64], &enc_fc2_b);
        h.add_f32("enc.ln_post.weight", &[enc_d as u64], &ln_post_w);
        h.add_f32("enc.ln_post.bias", &[enc_d as u64], &ln_post_b);
        h.add_q8_0("enc.proj1.weight", &[enc_d as u64, enc_d as u64], &proj1_w);
        h.add_f32("enc.proj1.bias", &[enc_d as u64], &proj1_b);
        h.add_q8_0("enc.proj2.weight", &[enc_d as u64, d as u64], &proj2_w);
        h.add_f32("enc.proj2.bias", &[d as u64], &proj2_b);
        h.add_q8_0("dec.token_embd.weight", &[d as u64, vocab_n as u64], &embed_w);
        h.add_f32("dec.output_norm.weight", &[d as u64], &dec_norm_w);
        h.add_f32("dec.blocks.0.norm_attn.weight", &[d as u64], &dec_attn_norm);
        h.add_q8_0("dec.blocks.0.attn.q.weight", &[d as u64, (dec_heads * dk) as u64], &dec_q_w);
        h.add_q8_0("dec.blocks.0.attn.k.weight", &[d as u64, (dec_kv_heads * dk) as u64], &dec_k_w);
        h.add_q8_0("dec.blocks.0.attn.v.weight", &[d as u64, (dec_kv_heads * dk) as u64], &dec_v_w);
        h.add_q8_0("dec.blocks.0.attn.o.weight", &[(dec_heads * dk) as u64, d as u64], &dec_o_w);
        h.add_f32("dec.blocks.0.attn.q_norm.weight", &[dk as u64], &dec_q_norm);
        h.add_f32("dec.blocks.0.attn.k_norm.weight", &[dk as u64], &dec_k_norm);
        h.add_f32("dec.blocks.0.norm_ffn.weight", &[d as u64], &dec_ffn_norm);
        h.add_q8_0("dec.blocks.0.ffn.gate.weight", &[d as u64, d_ff as u64], &dec_gate_w);
        h.add_q8_0("dec.blocks.0.ffn.up.weight", &[d as u64, d_ff as u64], &dec_up_w);
        h.add_q8_0("dec.blocks.0.ffn.down.weight", &[d_ff as u64, d as u64], &dec_down_w);

        (nat.finish(), h.finish())
    }

    #[test]
    fn handy_gguf_matches_native_and_replays_cache() {
        let (nat_bytes, handy_bytes) = make_synthetic_pair();
        let par: std::sync::Arc<dyn Parallel> = std::sync::Arc::new(crate::par::Serial);

        let nat_src = crate::gguf::MemSource(nat_bytes);
        let nat_g = crate::gguf::read_header(&nat_src).expect("read native header");
        let mut nat_loader = crate::cpu::CpuLoader::new(par.clone());
        let nat_model = load(&nat_g, &nat_src, &mut nat_loader).expect("load native qwen3_asr");
        let mut nat_ops = crate::cpu::CpuOps::new(nat_loader.finish(), &crate::kernels::PORTABLE, par.clone());

        let handy_src = crate::gguf::MemSource(handy_bytes);
        let handy_g = crate::gguf::read_header(&handy_src).expect("read handy header");
        let mut handy_loader = crate::cpu::CpuLoader::new(par.clone());
        let handy_model = load(&handy_g, &handy_src, &mut handy_loader).expect("load handy qwen3_asr");
        let handy_weights = handy_loader.finish();

        // Derived prompt tokens match native GGUF exactly.
        assert_eq!(handy_model.prefix_ids, nat_model.prefix_ids);
        assert_eq!(handy_model.suffix_ids, nat_model.suffix_ids);
        assert_eq!(handy_model.eos_ids, nat_model.eos_ids);
        assert_eq!(handy_model.asr_text_id, nat_model.asr_text_id);

        // Encode produces equivalent audio embeddings on both formats.
        let mut rng = crate::selftest::Rng::new(99);
        let mel = Mel { n_mel: 16, n_len: 20, n_len_org: 20, data: rng.fill(16 * 20, 1.0) };
        let nat_plan = nat_model.plan(&mut nat_ops, mel.n_len).expect("native plan");
        let (t_nat, emb_nat) = nat_model.encode(&mut nat_ops, &nat_plan, &mel).expect("native encode");

        let mut handy_ops = crate::cpu::CpuOps::new(handy_weights.clone(), &crate::kernels::PORTABLE, par.clone());
        let handy_plan = handy_model.plan(&mut handy_ops, mel.n_len).expect("handy plan");
        let (t_handy, emb_handy) = handy_model.encode(&mut handy_ops, &handy_plan, &mel).expect("handy encode");
        assert_eq!(t_nat, t_handy);
        assert_eq!(emb_nat.len(), emb_handy.len());
        let max_diff = emb_nat.iter().zip(emb_handy.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 2e-3, "handy vs native audio embedding max diff {max_diff}");

        // Panel cache replay consumes every weight and reproduces encode bit-for-bit.
        let mut replay = crate::cpu::CpuCacheReplay::new(handy_weights);
        let replay_model = load(&handy_g, &handy_src, &mut replay).expect("replay handy qwen3_asr");
        let replay_weights = replay.finish().expect("replay finish");
        let mut replay_ops = crate::cpu::CpuOps::new(replay_weights, &crate::kernels::PORTABLE, par);
        let replay_plan = replay_model.plan(&mut replay_ops, mel.n_len).expect("replay plan");
        let (_, emb_replay) = replay_model.encode(&mut replay_ops, &replay_plan, &mel).expect("replay encode");
        assert_eq!(emb_handy, emb_replay);

        // Language prompt suffix tokens.
        assert_eq!(handy_model.suffix_tokens(None).unwrap(), vec![4, 1, 6, 0, 9, 6]);
        assert_eq!(handy_model.suffix_tokens(Some("")).unwrap(), vec![4, 1, 6, 0, 9, 6]);
        assert_eq!(handy_model.suffix_tokens(Some("auto")).unwrap(), vec![4, 1, 6, 0, 9, 6]);
        assert_eq!(handy_model.suffix_tokens(Some("en")).unwrap(), vec![4, 1, 6, 0, 9, 6, 10, 11, 5]);
        assert_eq!(handy_model.suffix_tokens(Some("en-US")).unwrap(), vec![4, 1, 6, 0, 9, 6, 10, 11, 5]);
        assert_eq!(handy_model.suffix_tokens(Some("Japanese")).unwrap(), vec![4, 1, 6, 0, 9, 6, 10, 13, 5]);
        assert_eq!(handy_model.suffix_tokens(Some("yue")).unwrap(), vec![4, 1, 6, 0, 9, 6, 10, 14, 15, 5]);
        assert_eq!(handy_model.suffix_tokens(Some("zh-HK")).unwrap(), vec![4, 1, 6, 0, 9, 6, 10, 14, 15, 5]);
        assert_eq!(handy_model.suffix_tokens(Some("mk")).unwrap(), vec![4, 1, 6, 0, 9, 6, 10, 16, 17, 5]);
        assert_eq!(handy_model.suffix_tokens(Some("tl")).unwrap(), vec![4, 1, 6, 0, 9, 6, 10, 18, 5]);
        assert!(handy_model.suffix_tokens(Some("xx")).is_err());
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
