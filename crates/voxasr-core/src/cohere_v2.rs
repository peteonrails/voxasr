//! Cohere Transcribe 2.0 & 2.0 Nano (`general.architecture = cohere_v2` /
//! `cohere_asr_v2`): a FastConformer encoder with 8x SiLU conv subsampling,
//! RMSNorm, SwiGLU macaron FFNs, per-head QK RMSNorm and NeoX RoPE, a linear
//! bridge to the decoder width, and a pre-RMSNorm GQA Transformer decoder
//! with tied embeddings decoded greedily with a KV cache.

use crate::cohere::HostRows;
use crate::conformer::{encoder_len, Subsampler, SUB_CHUNK};
use crate::gguf::{Gguf, TensorSource};
use crate::load::{host, key_usize, mat, mat_from, vecw};
use crate::mel::MelConfig;
use crate::ops::{s2_len, Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};

pub struct EncLayer {
    pub norm_ff1: Weight,
    pub ff1_gate_up: Weight,
    pub ff1_gate_up_b: Option<Weight>,
    pub ff1_down: Weight,
    pub ff1_down_b: Option<Weight>,
    pub norm_attn: Weight,
    pub q: Weight,
    pub q_b: Option<Weight>,
    pub k: Weight,
    pub k_b: Option<Weight>,
    pub v: Weight,
    pub v_b: Option<Weight>,
    pub out: Weight,
    pub out_b: Option<Weight>,
    pub q_norm: Weight,
    pub k_norm: Weight,
    pub norm_conv: Weight,
    pub pw1: Weight,
    pub pw1_b: Option<Weight>,
    pub dw: Weight,
    pub bn_scale: Weight,
    pub bn_shift: Weight,
    pub pw2: Weight,
    pub pw2_b: Option<Weight>,
    pub norm_ff2: Weight,
    pub ff2_gate_up: Weight,
    pub ff2_gate_up_b: Option<Weight>,
    pub ff2_down: Weight,
    pub ff2_down_b: Option<Weight>,
}

pub enum SelfQkv {
    Stacked(Weight),
    Split { q: Weight, k: Weight, v: Weight },
}

pub struct DecLayer {
    pub norm_self: Weight,
    pub self_qkv: SelfQkv,
    pub self_out: Weight,
    pub self_q_norm: Weight,
    pub self_k_norm: Weight,
    pub norm_cross: Weight,
    pub cross_q: Weight,
    pub cross_k: Weight,
    pub cross_v: Weight,
    pub cross_out: Weight,
    pub cross_q_norm: Weight,
    pub cross_k_norm: Weight,
    pub norm_ff: Weight,
    pub ff_gate_up: Weight,
    pub ff_down: Weight,
}

pub struct CohereV2 {
    pub mel: MelConfig,
    pub mel_filters: Option<Vec<f32>>,
    pub mel_window: Option<Vec<f32>>,
    pub enc_d: usize,
    pub enc_heads: usize,
    pub enc_dk: usize,
    pub enc_d_ff: usize,
    pub enc_eps: f32,
    pub enc_rope_theta: f64,
    pub ffn_scale: f32,
    pub sub: Subsampler,
    pub enc_layers: Vec<EncLayer>,
    pub enc_final_norm: Weight,
    pub proj: Weight,
    pub d: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub cross_heads: usize,
    pub dk: usize,
    pub d_ff: usize,
    pub dec_eps: f32,
    pub dec_rope_theta: f64,
    pub max_seq: usize,
    pub vocab_n: usize,
    pub embed: Weight,
    pub embed_rows: HostRows,
    pub dec_layers: Vec<DecLayer>,
    pub dec_final_norm: Weight,
    pub head: Weight,
    pub vocab: Vec<String>,
    pub eos: usize,
    pub prefix: Vec<usize>,
    pub style_id: usize,
    pub transcript_styles: Vec<(String, usize)>,
    pub auto_lang_id: usize,
    pub languages: Vec<(String, usize)>,
    pub no_space_languages: Vec<String>,
    pub prompt: Vec<usize>,
    pub max_audio_clip_s: f32,
    pub overlap_s: f32,
    pub energy_window_samples: usize,
}

pub struct Plan {
    pub arena: ArenaId,
    pub cap_mel: usize,
    pub cap_t: usize,
    pub cap_rows: usize,
    pub mel: Buf,
    pub s1: Buf,
    pub s2a: Buf,
    pub s2b: Buf,
    pub s3a: Buf,
    pub s3b: Buf,
    pub x: Buf,
    pub h: Buf,
    pub q: Buf,
    pub k: Buf,
    pub v: Buf,
    pub big: Buf,
    pub att: Buf,
    pub glu: Buf,
    pub cv: Buf,
    pub enc_rope: Buf,
    pub enc: Buf,
    pub cross_tmp: Buf,
    pub cross_norm: Buf,
    pub cross_stride: usize,
    pub cross_k: Vec<Buf>,
    pub cross_v: Vec<Buf>,
    pub self_k: Vec<Buf>,
    pub self_v: Vec<Buf>,
    pub dec_rope: Buf,
    pub dec_x: Buf,
    pub dec_h: Buf,
    pub dec_qkv: Buf,
    pub dec_q: Buf,
    pub dec_k_tmp: Buf,
    pub dec_k_norm: Buf,
    pub dec_att: Buf,
    pub dec_ff_big: Buf,
    pub dec_ff: Buf,
    pub logits: Buf,
}

fn opt_vec(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, n: usize, on: bool) -> Result<Option<Weight>, String> {
    if on {
        Ok(Some(vecw(g, src, ops, name, n)?))
    } else {
        Ok(None)
    }
}

fn stacked_pair(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, a: &str, b: &str, rows_each: usize, cols: usize) -> Result<Weight, String> {
    let ia = g.expect(a, &[cols as u64, rows_each as u64])?;
    let ib = g.expect(b, &[cols as u64, rows_each as u64])?;
    mat_from(g, src, ops, a, &[ia, ib], 2 * rows_each, cols)
}

fn cat_bias_pair(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, a: &str, b: &str, n_each: usize) -> Result<Weight, String> {
    g.expect(a, &[n_each as u64])?;
    g.expect(b, &[n_each as u64])?;
    if let Some(w) = ops.take_cached(1, 2 * n_each, crate::ops::DType::F32) {
        return Ok(w);
    }
    let mut all = host(g, src, a, &[n_each as u64])?;
    all.extend_from_slice(&host(g, src, b, &[n_each as u64])?);
    ops.weight_f32(&all, 1, 2 * n_each).map_err(|e| format!("{}: {}", a, e))
}

/// NeoX RoPE table `[n_pos][dk]`: `dk/2` cosines then `dk/2` sines per position.
pub fn rope_table(n_pos: usize, dk: usize, theta: f64, out: &mut Vec<f32>) {
    let half = dk / 2;
    out.clear();
    out.resize(n_pos * dk, 0.0);
    let mut inv = vec![0.0f32; half];
    for (e, v) in inv.iter_mut().enumerate() {
        *v = 1.0 / (theta as f32).powf((2 * e) as f32 / dk as f32);
    }
    for pos in 0..n_pos {
        let p = pos as f32;
        for e in 0..half {
            let a = p * inv[e];
            out[pos * dk + e] = a.cos();
            out[pos * dk + half + e] = a.sin();
        }
    }
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink) -> Result<CohereV2, String> {
    let arch = g.get_str("general.architecture")?;
    if arch != "cohere_v2" && arch != "cohere_asr_v2" {
        return Err(String::from("not a cohere_v2 model"));
    }
    let k = |s: &str| key_usize(g, &format!("stt.cohere_v2.{}", s));
    if k("encoder.subsampling_factor")? != 8 {
        return Err(String::from("only 8x subsampling is supported"));
    }
    if g.get_str("stt.frontend.normalize")? != "per_feature" || g.get_str("stt.frontend.window")? != "hann" {
        return Err(String::from("unsupported frontend settings"));
    }
    let n_mels = key_usize(g, "stt.frontend.num_mels")?;
    let mel = MelConfig {
        sample_rate: key_usize(g, "stt.frontend.sample_rate")?,
        n_fft: key_usize(g, "stt.frontend.n_fft")?,
        win_length: key_usize(g, "stt.frontend.win_length")?,
        hop: key_usize(g, "stt.frontend.hop_length")?,
        n_mels,
        f_min: g.get_f64("stt.frontend.f_min")?,
        f_max: g.get_f64("stt.frontend.f_max")?,
        preemph: g.get_f64("stt.frontend.pre_emphasis")? as f32,
        normalize: true,
    };
    let n_bins = (mel.n_fft / 2 + 1) as u64;
    let mel_filters = if g.find("frontend.mel_filterbank").is_ok() { Some(host(g, src, "frontend.mel_filterbank", &[n_bins, n_mels as u64])?) } else { None };
    let mel_window = if g.find("frontend.window").is_ok() { Some(host(g, src, "frontend.window", &[mel.win_length as u64])?) } else { None };

    let enc_n_layers = k("encoder.n_layers")?;
    let enc_d = k("encoder.d_model")?;
    let enc_heads = k("encoder.n_heads")?;
    let enc_dk = k("encoder.head_dim").unwrap_or(enc_d / enc_heads);
    let enc_d_ff = k("encoder.d_ff")?;
    let kconv = k("encoder.conv_kernel")?;
    let channels = k("encoder.subsampling_channels")?;
    let enc_eps = g.get_f64("stt.cohere_v2.encoder.rms_norm_eps")? as f32;
    let enc_rope_theta = g.get_f64("stt.cohere_v2.encoder.rope_theta").unwrap_or(10000.0);
    let ffn_scale = g.get_f64("stt.cohere_v2.encoder.ffn_residual_scale").unwrap_or(0.5) as f32;
    let bn_eps = g.get_f64("stt.cohere_v2.encoder.conv_bn_eps").unwrap_or(1e-5) as f32;
    let mlp_bias = g.get_bool("stt.cohere_v2.encoder.mlp_bias").unwrap_or(true);
    let attn_bias = g.get_bool("stt.cohere_v2.encoder.attention_bias").unwrap_or(false);
    let attn_out_bias = g.get_bool("stt.cohere_v2.encoder.attention_output_bias").unwrap_or(true);
    let conv_bias = g.get_bool("stt.cohere_v2.encoder.conv_bias").unwrap_or(true);

    if enc_heads == 0 || enc_heads * enc_dk != enc_d || kconv % 2 != 1 {
        return Err(String::from("bad cohere_v2 encoder hyperparameters"));
    }

    let c = channels;
    let c64 = c as u64;
    let enc_d64 = enc_d as u64;
    let f3 = s2_len(s2_len(s2_len(n_mels)));
    let out_in = c * f3;
    let out_w = {
        g.expect("enc.pre_encode.out.weight", &[out_in as u64, enc_d64])?;
        if let Some(w) = ops.take_cached(enc_d, out_in, crate::ops::DType::F32) {
            w
        } else {
            let raw = host(g, src, "enc.pre_encode.out.weight", &[out_in as u64, enc_d64])?;
            let mut dst = vec![0.0f32; raw.len()];
            for o in 0..enc_d {
                for ch in 0..c {
                    for f in 0..f3 {
                        dst[o * out_in + f * c + ch] = raw[o * out_in + ch * f3 + f];
                    }
                }
            }
            ops.weight_f32(&dst, enc_d, out_in).map_err(|e| format!("enc.pre_encode.out.weight: {}", e))?
        }
    };
    let sub = Subsampler {
        channels: c,
        conv0_w: mat(g, src, ops, "enc.pre_encode.conv.0.weight", &[3, 3, 1, c64], c, 9)?,
        conv0_b: vecw(g, src, ops, "enc.pre_encode.conv.0.bias", c)?,
        dw1_w: mat(g, src, ops, "enc.pre_encode.conv.2.weight", &[3, 3, 1, c64], c, 9)?,
        dw1_b: vecw(g, src, ops, "enc.pre_encode.conv.2.bias", c)?,
        pw1_w: mat(g, src, ops, "enc.pre_encode.conv.3.weight", &[1, 1, c64, c64], c, c)?,
        pw1_b: vecw(g, src, ops, "enc.pre_encode.conv.3.bias", c)?,
        dw2_w: mat(g, src, ops, "enc.pre_encode.conv.5.weight", &[3, 3, 1, c64], c, 9)?,
        dw2_b: vecw(g, src, ops, "enc.pre_encode.conv.5.bias", c)?,
        pw2_w: mat(g, src, ops, "enc.pre_encode.conv.6.weight", &[1, 1, c64, c64], c, c)?,
        pw2_b: vecw(g, src, ops, "enc.pre_encode.conv.6.bias", c)?,
        out_w,
        out_b: vecw(g, src, ops, "enc.pre_encode.out.bias", enc_d)?,
    };

    let mut enc_layers = Vec::with_capacity(enc_n_layers);
    for li in 0..enc_n_layers {
        let p = |s: &str| format!("enc.blocks.{}.{}", li, s);
        let ff1_gate_up_b = if mlp_bias { Some(cat_bias_pair(g, src, ops, &p("ff1.gate_proj.bias"), &p("ff1.up_proj.bias"), enc_d_ff)?) } else { None };
        let ff2_gate_up_b = if mlp_bias { Some(cat_bias_pair(g, src, ops, &p("ff2.gate_proj.bias"), &p("ff2.up_proj.bias"), enc_d_ff)?) } else { None };
        let norm_ff1 = vecw(g, src, ops, &p("norm_ff1.weight"), enc_d)?;
        let ff1_gate_up = stacked_pair(g, src, ops, &p("ff1.gate_proj.weight"), &p("ff1.up_proj.weight"), enc_d_ff, enc_d)?;
        let ff1_down = mat(g, src, ops, &p("ff1.down_proj.weight"), &[enc_d_ff as u64, enc_d64], enc_d, enc_d_ff)?;
        let ff1_down_b = opt_vec(g, src, ops, &p("ff1.down_proj.bias"), enc_d, mlp_bias)?;
        let norm_attn = vecw(g, src, ops, &p("norm_attn.weight"), enc_d)?;
        let q = mat(g, src, ops, &p("attn.linear_q.weight"), &[enc_d64, enc_d64], enc_d, enc_d)?;
        let q_b = opt_vec(g, src, ops, &p("attn.linear_q.bias"), enc_d, attn_bias)?;
        let k = mat(g, src, ops, &p("attn.linear_k.weight"), &[enc_d64, enc_d64], enc_d, enc_d)?;
        let k_b = opt_vec(g, src, ops, &p("attn.linear_k.bias"), enc_d, attn_bias)?;
        let v = mat(g, src, ops, &p("attn.linear_v.weight"), &[enc_d64, enc_d64], enc_d, enc_d)?;
        let v_b = opt_vec(g, src, ops, &p("attn.linear_v.bias"), enc_d, attn_bias)?;
        let out = mat(g, src, ops, &p("attn.linear_out.weight"), &[enc_d64, enc_d64], enc_d, enc_d)?;
        let out_b = opt_vec(g, src, ops, &p("attn.linear_out.bias"), enc_d, attn_out_bias)?;
        let q_norm = vecw(g, src, ops, &p("attn.q_norm.weight"), enc_dk)?;
        let k_norm = vecw(g, src, ops, &p("attn.k_norm.weight"), enc_dk)?;
        let norm_conv = vecw(g, src, ops, &p("norm_conv.weight"), enc_d)?;
        let pw1 = mat(g, src, ops, &p("conv.pointwise1.weight"), &[enc_d64, 2 * enc_d64], 2 * enc_d, enc_d)?;
        let pw1_b = opt_vec(g, src, ops, &p("conv.pointwise1.bias"), 2 * enc_d, conv_bias)?;
        let dw = mat(g, src, ops, &p("conv.depthwise.weight"), &[kconv as u64, 1, enc_d64], enc_d, kconv)?;
        let (bn_scale, bn_shift) = {
            g.expect(&p("conv.bn.weight"), &[enc_d64])?;
            g.expect(&p("conv.bn.bias"), &[enc_d64])?;
            g.expect(&p("conv.bn.running_mean"), &[enc_d64])?;
            g.expect(&p("conv.bn.running_var"), &[enc_d64])?;
            if conv_bias {
                g.expect(&p("conv.depthwise.bias"), &[enc_d64])?;
            }
            if let (Some(sc), Some(sh)) = (ops.take_cached(1, enc_d, crate::ops::DType::F32), ops.take_cached(1, enc_d, crate::ops::DType::F32)) {
                (sc, sh)
            } else {
                let bw = host(g, src, &p("conv.bn.weight"), &[enc_d64])?;
                let bb = host(g, src, &p("conv.bn.bias"), &[enc_d64])?;
                let bm = host(g, src, &p("conv.bn.running_mean"), &[enc_d64])?;
                let bv = host(g, src, &p("conv.bn.running_var"), &[enc_d64])?;
                let dwb = if conv_bias { host(g, src, &p("conv.depthwise.bias"), &[enc_d64])? } else { vec![0.0f32; enc_d] };
                let mut scale = vec![0.0f32; enc_d];
                let mut shift = vec![0.0f32; enc_d];
                for j in 0..enc_d {
                    let s = bw[j] / (bv[j] + bn_eps).sqrt();
                    scale[j] = s;
                    shift[j] = bb[j] - bm[j] * s + dwb[j] * s;
                }
                (ops.weight_f32(&scale, 1, enc_d)?, ops.weight_f32(&shift, 1, enc_d)?)
            }
        };
        enc_layers.push(EncLayer {
            norm_ff1,
            ff1_gate_up,
            ff1_gate_up_b,
            ff1_down,
            ff1_down_b,
            norm_attn,
            q,
            q_b,
            k,
            k_b,
            v,
            v_b,
            out,
            out_b,
            q_norm,
            k_norm,
            norm_conv,
            pw1,
            pw1_b,
            dw,
            bn_scale,
            bn_shift,
            pw2: mat(g, src, ops, &p("conv.pointwise2.weight"), &[enc_d64, enc_d64], enc_d, enc_d)?,
            pw2_b: opt_vec(g, src, ops, &p("conv.pointwise2.bias"), enc_d, conv_bias)?,
            norm_ff2: vecw(g, src, ops, &p("norm_ff2.weight"), enc_d)?,
            ff2_gate_up: stacked_pair(g, src, ops, &p("ff2.gate_proj.weight"), &p("ff2.up_proj.weight"), enc_d_ff, enc_d)?,
            ff2_gate_up_b,
            ff2_down: mat(g, src, ops, &p("ff2.down_proj.weight"), &[enc_d_ff as u64, enc_d64], enc_d, enc_d_ff)?,
            ff2_down_b: opt_vec(g, src, ops, &p("ff2.down_proj.bias"), enc_d, mlp_bias)?,
        });
    }
    let enc_final_norm = vecw(g, src, ops, "enc.final_norm.weight", enc_d)?;

    let dec_n_layers = k("decoder.n_layers")?;
    let d = k("decoder.d_model")?;
    let heads = k("decoder.n_heads")?;
    let kv_heads = k("decoder.n_kv_heads").unwrap_or(heads);
    let cross_heads = k("decoder.cross_n_heads").unwrap_or(heads);
    let dk = k("decoder.head_dim").unwrap_or(d / heads);
    let d_ff = k("decoder.d_ff")?;
    let dec_eps = g.get_f64("stt.cohere_v2.decoder.rms_norm_eps")? as f32;
    let dec_rope_theta = g.get_f64("stt.cohere_v2.decoder.rope_theta").unwrap_or(10000.0);
    let max_seq = k("generation.max_length").unwrap_or(512).min(k("decoder.max_position_embeddings").unwrap_or(4096));

    if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || heads * dk != d || cross_heads * dk != d {
        return Err(String::from("bad cohere_v2 decoder hyperparameters"));
    }

    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    let vocab_n = vocab.len();
    let d64 = d as u64;
    let d_kv = kv_heads * dk;
    let d_kv64 = d_kv as u64;
    let v64 = vocab_n as u64;

    let proj = mat(g, src, ops, "enc_dec_proj.weight", &[enc_d64, d64], d, enc_d)?;
    let embed = mat(g, src, ops, "dec.embed.token.weight", &[d64, v64], vocab_n, d)?;
    let embed_rows = HostRows::from_gguf(g, src, "dec.embed.token.weight", vocab_n, d)?;
    let tied = g.get_bool("stt.cohere_v2.decoder.tied_head").unwrap_or(true);
    let head = if tied { embed } else { mat(g, src, ops, "head.weight", &[d64, v64], vocab_n, d)? };

    let mut dec_layers = Vec::with_capacity(dec_n_layers);
    for li in 0..dec_n_layers {
        let p = |s: &str| format!("dec.blocks.{}.{}", li, s);
        let qn = p("self_attn.q.weight");
        let kn = p("self_attn.k.weight");
        let vn = p("self_attn.v.weight");
        let iq = g.expect(&qn, &[d64, d64])?;
        let ik = g.expect(&kn, &[d64, d_kv64])?;
        let iv = g.expect(&vn, &[d64, d_kv64])?;
        let self_qkv = if g.tensors[iq].dtype == g.tensors[ik].dtype && g.tensors[iq].dtype == g.tensors[iv].dtype {
            SelfQkv::Stacked(mat_from(g, src, ops, &qn, &[iq, ik, iv], d + 2 * d_kv, d)?)
        } else {
            SelfQkv::Split {
                q: mat(g, src, ops, &qn, &[d64, d64], d, d)?,
                k: mat(g, src, ops, &kn, &[d64, d_kv64], d_kv, d)?,
                v: mat(g, src, ops, &vn, &[d64, d_kv64], d_kv, d)?,
            }
        };
        dec_layers.push(DecLayer {
            norm_self: vecw(g, src, ops, &p("norm_self.weight"), d)?,
            self_qkv,
            self_out: mat(g, src, ops, &p("self_attn.out.weight"), &[d64, d64], d, d)?,
            self_q_norm: vecw(g, src, ops, &p("self_attn.q_norm.weight"), dk)?,
            self_k_norm: vecw(g, src, ops, &p("self_attn.k_norm.weight"), dk)?,
            norm_cross: vecw(g, src, ops, &p("norm_cross.weight"), d)?,
            cross_q: mat(g, src, ops, &p("cross_attn.q.weight"), &[d64, d64], d, d)?,
            cross_k: mat(g, src, ops, &p("cross_attn.k.weight"), &[d64, d64], d, d)?,
            cross_v: mat(g, src, ops, &p("cross_attn.v.weight"), &[d64, d64], d, d)?,
            cross_out: mat(g, src, ops, &p("cross_attn.out.weight"), &[d64, d64], d, d)?,
            cross_q_norm: vecw(g, src, ops, &p("cross_attn.q_norm.weight"), dk)?,
            cross_k_norm: vecw(g, src, ops, &p("cross_attn.k_norm.weight"), dk)?,
            norm_ff: vecw(g, src, ops, &p("norm_ff.weight"), d)?,
            ff_gate_up: stacked_pair(g, src, ops, &p("ffn.gate_proj.weight"), &p("ffn.up_proj.weight"), d_ff, d)?,
            ff_down: mat(g, src, ops, &p("ffn.down_proj.weight"), &[d_ff as u64, d64], d, d_ff)?,
        });
    }
    let dec_final_norm = vecw(g, src, ops, "dec.final_norm.weight", d)?;
    let eos = g.get_u64("tokenizer.ggml.eos_token_id")? as usize;

    let prefix: Vec<usize> = g.get_ints("stt.cohere_v2.prompt.prefix_token_ids")?.into_iter().map(|v| v as usize).collect();
    let styles = g.get_strings("stt.cohere_v2.prompt.transcript_styles")?;
    let style_ids = g.get_ints("stt.cohere_v2.prompt.transcript_style_token_ids")?;
    if styles.len() != style_ids.len() {
        return Err(String::from("mismatched prompt transcript styles and token ids"));
    }
    let def_style = g.get_str("stt.cohere_v2.prompt.default_transcript_style").unwrap_or("verbatim");
    let style_idx = styles.iter().position(|s| s == def_style).unwrap_or(0);
    let style_id = *style_ids.get(style_idx).ok_or_else(|| String::from("missing default transcript style id"))? as usize;
    let transcript_styles: Vec<(String, usize)> = styles.into_iter().zip(style_ids.into_iter().map(|v| v as usize)).collect();
    let langs = g.get_strings("stt.cohere_v2.prompt.languages")?;
    let lang_ids = g.get_ints("stt.cohere_v2.prompt.language_token_ids")?;
    if langs.len() != lang_ids.len() {
        return Err(String::from("mismatched prompt languages and token ids"));
    }
    let languages: Vec<(String, usize)> = langs.into_iter().zip(lang_ids.into_iter().map(|v| v as usize)).collect();
    let auto_lang_id = key_usize(g, "stt.cohere_v2.prompt.auto_language_token_id")?;
    let no_space_languages = g.get_strings("stt.cohere_v2.no_space_languages").unwrap_or_default();
    let mut prompt = prefix.clone();
    prompt.push(style_id);
    prompt.push(auto_lang_id);

    let max_audio_clip_s = g.get_f64("stt.cohere_v2.chunk.max_audio_clip_s").unwrap_or(35.0) as f32;
    let overlap_s = g.get_f64("stt.cohere_v2.chunk.overlap_s").unwrap_or(5.0) as f32;
    let energy_window_samples = key_usize(g, "stt.cohere_v2.chunk.energy_window_samples").unwrap_or(1600);

    Ok(CohereV2 {
        mel,
        mel_filters,
        mel_window,
        enc_d,
        enc_heads,
        enc_dk,
        enc_d_ff,
        enc_eps,
        enc_rope_theta,
        ffn_scale,
        sub,
        enc_layers,
        enc_final_norm,
        proj,
        d,
        heads,
        kv_heads,
        cross_heads,
        dk,
        d_ff,
        dec_eps,
        dec_rope_theta,
        max_seq,
        vocab_n,
        embed,
        embed_rows,
        dec_layers,
        dec_final_norm,
        head,
        vocab,
        eos,
        prefix,
        style_id,
        transcript_styles,
        auto_lang_id,
        languages,
        no_space_languages,
        prompt,
        max_audio_clip_s,
        overlap_s,
        energy_window_samples,
    })
}

/// Resolve a requested transcript style name (`"verbatim"`, `"clean"`, etc.)
/// against the GGUF's `transcript_styles` table, returning the matching token
/// ID or `default_style_id` when `style` is `None` or empty.
pub fn resolve_transcript_style(
    styles: &[(String, usize)],
    default_style_id: usize,
    style: Option<&str>,
) -> Result<usize, String> {
    let Some(raw) = style.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(default_style_id);
    };
    if let Some((_, id)) = styles.iter().find(|(name, _)| name.eq_ignore_ascii_case(raw)) {
        return Ok(*id);
    }
    // Accept "clean", "clean_verbatim", and "clean-verbatim" interchangeably
    // depending on the exact style label stored in the GGUF metadata.
    let norm = raw.to_ascii_lowercase().replace('-', "_");
    let aliases: &[&str] = match norm.as_str() {
        "clean" | "clean_verbatim" => &["clean", "clean_verbatim", "clean-verbatim"],
        _ => &[],
    };
    for alias in aliases {
        if let Some((_, id)) = styles.iter().find(|(name, _)| name.eq_ignore_ascii_case(alias)) {
            return Ok(*id);
        }
    }
    let available: Vec<&str> = styles.iter().map(|(name, _)| name.as_str()).collect();
    Err(format!(
        "unsupported transcript style '{}' (available: {})",
        raw,
        available.join(", ")
    ))
}

impl CohereV2 {
    pub fn prompt_for(&self, lang: Option<&str>) -> Result<Vec<usize>, String> {
        self.prompt_for_with_style(lang, None)
    }

    pub fn prompt_for_with_style(&self, lang: Option<&str>, style: Option<&str>) -> Result<Vec<usize>, String> {
        let style_id = resolve_transcript_style(&self.transcript_styles, self.style_id, style)?;
        let lang_id = match lang.filter(|l| !l.is_empty() && *l != "auto") {
            None => self.auto_lang_id,
            Some(code) => self
                .languages
                .iter()
                .find(|(c, _)| c == code)
                .map(|(_, id)| *id)
                .ok_or_else(|| format!("unsupported language '{}'", code))?,
        };
        let mut out = self.prefix.clone();
        out.push(style_id);
        out.push(lang_id);
        Ok(out)
    }

    pub fn plan(&self, ops: &mut dyn Ops, cap_mel: usize, cap_rows: usize) -> Result<Plan, EngineError> {
        let c = self.sub.channels;
        let f1 = s2_len(self.mel.n_mels);
        let f2 = s2_len(f1);
        let f3 = s2_len(f2);
        let t1 = s2_len(cap_mel);
        let t2 = s2_len(t1);
        let t = encoder_len(cap_mel);
        let rows = cap_rows.max(1);
        let ed = self.enc_d;
        let wide = (2 * self.enc_d_ff).max(2 * ed);
        let d = self.d;
        let d_kv = self.kv_heads * self.dk;
        let d_cross = self.cross_heads * self.dk;
        // Pad power-of-2 cross-attention row strides by 16 floats (64 bytes)
        // to break L1D cache set aliasing (e.g. 1024 floats = exact 4 KB stride).
        let cross_stride = if d_cross >= 512 && d_cross.is_power_of_two() { d_cross + 16 } else { d_cross };
        let a = ops.arena_create();
        let alias = |b: Buf, len: usize| Buf { id: b.id, len, off: b.off };
        let w3 = t.min(SUB_CHUNK + 1);
        let res = (|| -> Result<Plan, EngineError> {
            let s1 = ops.buffer(a, t1.min(4 * w3) * f1 * c)?;
            let s3b = if s1.len >= t * f3 * c { alias(s1, t * f3 * c) } else { ops.buffer(a, t * f3 * c)? };
            let mut cross_k = Vec::with_capacity(self.dec_layers.len());
            let mut cross_v = Vec::with_capacity(self.dec_layers.len());
            let mut self_k = Vec::with_capacity(self.dec_layers.len());
            let mut self_v = Vec::with_capacity(self.dec_layers.len());
            for _ in 0..self.dec_layers.len() {
                cross_k.push(ops.buffer(a, t * cross_stride)?);
                cross_v.push(ops.buffer(a, t * cross_stride)?);
                self_k.push(ops.buffer(a, self.max_seq * d_kv)?);
                self_v.push(ops.buffer(a, self.max_seq * d_kv)?);
            }
            let enc_rope = ops.buffer(a, t * self.enc_dk)?;
            let dec_rope = ops.buffer(a, self.max_seq * self.dk)?;
            let mut rt = Vec::new();
            rope_table(t, self.enc_dk, self.enc_rope_theta, &mut rt);
            ops.write(enc_rope, &rt)?;
            rope_table(self.max_seq, self.dk, self.dec_rope_theta, &mut rt);
            ops.write(dec_rope, &rt)?;
            Ok(Plan {
                arena: a,
                cap_mel,
                cap_t: t,
                cap_rows: rows,
                mel: ops.buffer(a, cap_mel * self.mel.n_mels)?,
                s1,
                s2a: ops.buffer(a, t2.min(2 * w3) * f2 * c)?,
                s2b: alias(s1, t2.min(2 * w3) * f2 * c),
                s3a: ops.buffer(a, t * f3 * c)?,
                s3b,
                x: ops.buffer(a, t * ed)?,
                h: ops.buffer(a, t * ed)?,
                q: ops.buffer(a, t * ed)?,
                k: ops.buffer(a, t * ed)?,
                v: ops.buffer(a, t * ed)?,
                big: ops.buffer(a, t * wide)?,
                att: ops.buffer(a, t * ed)?,
                glu: ops.buffer(a, t * self.enc_d_ff.max(ed))?,
                cv: ops.buffer(a, t * ed)?,
                enc_rope,
                enc: ops.buffer(a, t * d)?,
                cross_tmp: ops.buffer(a, t * d_cross)?,
                cross_norm: ops.buffer(a, t * d_cross)?,
                cross_stride,
                cross_k,
                cross_v,
                self_k,
                self_v,
                dec_rope,
                dec_x: ops.buffer(a, rows * d)?,
                dec_h: ops.buffer(a, rows * d)?,
                dec_qkv: ops.buffer(a, rows * (d + 2 * d_kv))?,
                dec_q: ops.buffer(a, rows * d)?,
                dec_k_tmp: ops.buffer(a, rows * d_kv)?,
                dec_k_norm: ops.buffer(a, rows * d_kv)?,
                dec_att: ops.buffer(a, rows * d)?,
                dec_ff_big: ops.buffer(a, rows * 2 * self.d_ff)?,
                dec_ff: ops.buffer(a, rows * self.d_ff)?,
                logits: ops.buffer(a, self.vocab_n + 1)?,
            })
        })();
        if res.is_err() {
            ops.arena_free(a);
        }
        res
    }

    pub fn subsample(&self, ops: &mut dyn Ops, plan: &Plan, n_mel: usize) -> usize {
        let s = &self.sub;
        let c = s.channels;
        let f0 = self.mel.n_mels;
        let f1 = s2_len(f0);
        let f2 = s2_len(f1);
        let f3 = s2_len(f2);
        let t = encoder_len(n_mel);
        let mut windows: Vec<(usize, usize)> = Vec::new();
        let mut q = 0;
        while q + SUB_CHUNK < t {
            windows.push((q, q + SUB_CHUNK));
            q += SUB_CHUNK;
        }
        windows.push((t.saturating_sub(SUB_CHUNK), t));
        for &(q0, q1) in windows.iter().rev() {
            let skip = q0.min(1);
            let start = 8 * (q0 - skip);
            let end = if q1 == t { n_mel } else { 8 * q1 };
            let l1 = s2_len(end - start);
            let l2 = s2_len(l1);
            let s3 = plan.s3a.view((q0 - skip) * f3 * c);
            ops.conv2d_s2_silu(plan.mel.view(start * f0), plan.s1, end - start, f0, &s.conv0_w, &s.conv0_b);
            ops.dwconv2d_s2(plan.s1, plan.s2a, l1, f1, c, &s.dw1_w, &s.dw1_b);
            ops.matmul(plan.s2a, &s.pw1_w, Some(&s.pw1_b), plan.s2b, l2 * f2, Act::Silu, 0.0);
            ops.dwconv2d_s2(plan.s2b, s3, l2, f2, c, &s.dw2_w, &s.dw2_b);
        }
        ops.matmul(plan.s3a, &s.pw2_w, Some(&s.pw2_b), plan.s3b, t * f3, Act::Silu, 0.0);
        ops.matmul(plan.s3b, &s.out_w, Some(&s.out_b), plan.x, t, Act::None, 0.0);
        t
    }

    pub fn encode_layers_each(&self, ops: &mut dyn Ops, plan: &Plan, t: usize, after: &mut dyn FnMut(&mut dyn Ops, usize, Buf)) -> Buf {
        let d = self.enc_d;
        let heads = self.enc_heads;
        let dk = self.enc_dk;
        let eps = self.enc_eps;
        let ffn_s = self.ffn_scale;
        for (li, l) in self.enc_layers.iter().enumerate() {
            ops.rms_norm(plan.x, plan.h, t, d, &l.norm_ff1, eps);
            ops.matmul(plan.h, &l.ff1_gate_up, l.ff1_gate_up_b.as_ref(), plan.big, t, Act::None, 0.0);
            ops.swiglu(plan.big, plan.glu, t, self.enc_d_ff);
            ops.matmul(plan.glu, &l.ff1_down, l.ff1_down_b.as_ref(), plan.x, t, Act::None, ffn_s);

            ops.rms_norm(plan.x, plan.h, t, d, &l.norm_attn, eps);
            ops.matmul(plan.h, &l.q, l.q_b.as_ref(), plan.q, t, Act::None, 0.0);
            ops.matmul(plan.h, &l.k, l.k_b.as_ref(), plan.k, t, Act::None, 0.0);
            ops.matmul(plan.h, &l.v, l.v_b.as_ref(), plan.v, t, Act::None, 0.0);
            ops.rms_norm(plan.q, plan.h, t * heads, dk, &l.q_norm, eps);
            ops.rope(plan.h, plan.q, t, heads, dk, plan.enc_rope);
            ops.rms_norm(plan.k, plan.h, t * heads, dk, &l.k_norm, eps);
            ops.rope(plan.h, plan.k, t, heads, dk, plan.enc_rope);
            ops.mha(plan.q, d, plan.k, plan.v, d, plan.att, t, t, heads, dk, None);
            ops.matmul(plan.att, &l.out, l.out_b.as_ref(), plan.x, t, Act::None, 1.0);

            ops.rms_norm(plan.x, plan.h, t, d, &l.norm_conv, eps);
            ops.matmul(plan.h, &l.pw1, l.pw1_b.as_ref(), plan.big, t, Act::None, 0.0);
            ops.glu(plan.big, plan.glu, t, d);
            ops.dwconv1d_bn_silu(plan.glu, plan.cv, t, d, &l.dw, &l.bn_scale, &l.bn_shift);
            ops.matmul(plan.cv, &l.pw2, l.pw2_b.as_ref(), plan.x, t, Act::None, 1.0);

            ops.rms_norm(plan.x, plan.h, t, d, &l.norm_ff2, eps);
            ops.matmul(plan.h, &l.ff2_gate_up, l.ff2_gate_up_b.as_ref(), plan.big, t, Act::None, 0.0);
            ops.swiglu(plan.big, plan.glu, t, self.enc_d_ff);
            ops.matmul(plan.glu, &l.ff2_down, l.ff2_down_b.as_ref(), plan.x, t, Act::None, ffn_s);

            after(ops, li, plan.x);
        }
        ops.rms_norm(plan.x, plan.h, t, d, &self.enc_final_norm, eps);
        plan.h
    }

    pub fn run_encoder(&self, ops: &mut dyn Ops, plan: &Plan, n_mel: usize) -> (usize, Buf) {
        let t = self.subsample(ops, plan, n_mel);
        let out = self.encode_layers_each(ops, plan, t, &mut |_, _, _| {});
        (t, out)
    }

    pub fn queue_cross(&self, ops: &mut dyn Ops, plan: &Plan, enc_out: Buf, t: usize) {
        let d_cross = self.cross_heads * self.dk;
        ops.matmul(enc_out, &self.proj, None, plan.enc, t, Act::None, 0.0);
        for (li, l) in self.dec_layers.iter().enumerate() {
            ops.matmul(plan.enc, &l.cross_k, None, plan.cross_tmp, t, Act::None, 0.0);
            if plan.cross_stride == d_cross {
                ops.rms_norm(plan.cross_tmp, plan.cross_k[li], t * self.cross_heads, self.dk, &l.cross_k_norm, self.dec_eps);
                ops.matmul(plan.enc, &l.cross_v, None, plan.cross_v[li], t, Act::None, 0.0);
            } else {
                ops.rms_norm(plan.cross_tmp, plan.cross_norm, t * self.cross_heads, self.dk, &l.cross_k_norm, self.dec_eps);
                ops.copy_cols(plan.cross_norm, plan.cross_k[li], t, d_cross, d_cross, plan.cross_stride, 0);
                ops.matmul(plan.enc, &l.cross_v, None, plan.cross_tmp, t, Act::None, 0.0);
                ops.copy_cols(plan.cross_tmp, plan.cross_v[li], t, d_cross, d_cross, plan.cross_stride, 0);
            }
        }
    }

    pub fn embed(&self, tokens: &[usize], out: &mut [f32]) {
        let d = self.d;
        for (r, &tok) in tokens.iter().enumerate() {
            self.embed_rows.row(tok.min(self.vocab_n - 1), &mut out[r * d..(r + 1) * d]);
        }
    }

    pub fn queue_tokens(&self, ops: &mut dyn Ops, plan: &Plan, rows: usize, p0: usize, t: usize) {
        let d = self.d;
        let heads = self.heads;
        let kv_heads = self.kv_heads;
        let dk = self.dk;
        let d_kv = kv_heads * dk;
        let eps = self.dec_eps;
        let rope = plan.dec_rope.view(p0 * dk);
        for (li, l) in self.dec_layers.iter().enumerate() {
            ops.rms_norm(plan.dec_x, plan.dec_h, rows, d, &l.norm_self, eps);
            match &l.self_qkv {
                SelfQkv::Stacked(w) => {
                    let qkv_w = d + 2 * d_kv;
                    ops.matmul(plan.dec_h, w, None, plan.dec_qkv, rows, Act::None, 0.0);
                    ops.copy_cols(plan.dec_qkv.view(d + d_kv), plan.self_v[li].view(p0 * d_kv), rows, d_kv, qkv_w, d_kv, 0);
                    if rows == 1 {
                        ops.rms_norm(plan.dec_qkv, plan.dec_att, heads, dk, &l.self_q_norm, eps);
                        ops.rope(plan.dec_att, plan.dec_q, 1, heads, dk, rope);
                        ops.rms_norm(plan.dec_qkv.view(d), plan.dec_k_norm, kv_heads, dk, &l.self_k_norm, eps);
                        ops.rope(plan.dec_k_norm, plan.self_k[li].view(p0 * d_kv), 1, kv_heads, dk, rope);
                    } else {
                        ops.copy_cols(plan.dec_qkv, plan.dec_q, rows, d, qkv_w, d, 0);
                        ops.copy_cols(plan.dec_qkv.view(d), plan.dec_k_tmp, rows, d_kv, qkv_w, d_kv, 0);
                        ops.rms_norm(plan.dec_q, plan.dec_att, rows * heads, dk, &l.self_q_norm, eps);
                        ops.rope(plan.dec_att, plan.dec_q, rows, heads, dk, rope);
                        ops.rms_norm(plan.dec_k_tmp, plan.dec_k_norm, rows * kv_heads, dk, &l.self_k_norm, eps);
                        ops.rope(plan.dec_k_norm, plan.self_k[li].view(p0 * d_kv), rows, kv_heads, dk, rope);
                    }
                }
                SelfQkv::Split { q, k, v } => {
                    ops.matmul(plan.dec_h, q, None, plan.dec_q, rows, Act::None, 0.0);
                    ops.matmul(plan.dec_h, k, None, plan.dec_k_tmp, rows, Act::None, 0.0);
                    ops.matmul(plan.dec_h, v, None, plan.self_v[li].view(p0 * d_kv), rows, Act::None, 0.0);
                    ops.rms_norm(plan.dec_q, plan.dec_att, rows * heads, dk, &l.self_q_norm, eps);
                    ops.rope(plan.dec_att, plan.dec_q, rows, heads, dk, rope);
                    ops.rms_norm(plan.dec_k_tmp, plan.dec_k_norm, rows * kv_heads, dk, &l.self_k_norm, eps);
                    ops.rope(plan.dec_k_norm, plan.self_k[li].view(p0 * d_kv), rows, kv_heads, dk, rope);
                }
            }
            ops.gqa(plan.dec_q, d, plan.self_k[li], plan.self_v[li], d_kv, plan.dec_att, rows, p0 + rows, heads, kv_heads, dk, Some(p0));
            ops.matmul(plan.dec_att, &l.self_out, None, plan.dec_x, rows, Act::None, 1.0);

            ops.rms_norm(plan.dec_x, plan.dec_h, rows, d, &l.norm_cross, eps);
            ops.matmul(plan.dec_h, &l.cross_q, None, plan.dec_q, rows, Act::None, 0.0);
            ops.rms_norm(plan.dec_q, plan.dec_h, rows * heads, dk, &l.cross_q_norm, eps);
            ops.gqa(plan.dec_h, d, plan.cross_k[li], plan.cross_v[li], plan.cross_stride, plan.dec_att, rows, t, heads, self.cross_heads, dk, None);
            ops.matmul(plan.dec_att, &l.cross_out, None, plan.dec_x, rows, Act::None, 1.0);

            ops.rms_norm(plan.dec_x, plan.dec_h, rows, d, &l.norm_ff, eps);
            ops.matmul(plan.dec_h, &l.ff_gate_up, None, plan.dec_ff_big, rows, Act::None, 0.0);
            ops.swiglu(plan.dec_ff_big, plan.dec_ff, rows, self.d_ff);
            ops.matmul(plan.dec_ff, &l.ff_down, None, plan.dec_x, rows, Act::None, 1.0);
        }
        let last = plan.dec_x.view((rows - 1) * d);
        ops.rms_norm(last, plan.dec_h, 1, d, &self.dec_final_norm, eps);
        ops.matmul(plan.dec_h, &self.head, None, plan.logits, 1, Act::None, 0.0);
    }

    pub fn greedy(&self, ops: &mut dyn Ops, plan: &Plan, prompt: &[usize], t: usize, host: &mut Vec<f32>) -> Result<Vec<usize>, EngineError> {
        let d = self.d;
        let p = prompt.len();
        if p == 0 || p > plan.cap_rows || p >= self.max_seq {
            return Err(EngineError::Failed(String::from("prompt does not fit the decoder plan")));
        }
        host.resize(p * d, 0.0);
        self.embed(prompt, &mut host[..p * d]);
        ops.upload(plan.dec_x, &host[..p * d])?;
        self.queue_tokens(ops, plan, p, 0, t);
        let mut out: Vec<usize> = Vec::new();
        loop {
            let tok = ops.argmax(plan.logits, self.vocab_n)?;
            if tok == self.eos {
                break;
            }
            out.push(tok);
            let pos = p + out.len() - 1;
            if pos >= self.max_seq {
                break;
            }
            self.embed(&[tok], &mut host[..d]);
            ops.upload(plan.dec_x, &host[..d])?;
            self.queue_tokens(ops, plan, 1, pos, t);
        }
        Ok(out)
    }

    /// Split audio longer than `max_audio_clip_s` into pieces at minimum-energy
    /// windows within the trailing `overlap_s` of each chunk.
    pub fn split_chunks(&self, pcm: &[f32]) -> Vec<(usize, usize)> {
        let sr = self.mel.sample_rate;
        let max_len = (self.max_audio_clip_s * sr as f32) as usize;
        if max_len == 0 || pcm.len() <= max_len {
            return vec![(0, pcm.len())];
        }
        let search = ((self.overlap_s * sr as f32) as usize).min(max_len / 2);
        let win = self.energy_window_samples.max(1);
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < pcm.len() {
            let end = (start + max_len).min(pcm.len());
            if end == pcm.len() {
                chunks.push((start, end));
                break;
            }
            let lo = end.saturating_sub(search).max(start + win);
            let mut best_pos = end;
            let mut best_e = f64::INFINITY;
            if lo + win <= end {
                let mut e: f64 = pcm[lo..lo + win].iter().map(|&s| (s as f64) * (s as f64)).sum();
                best_e = e;
                best_pos = lo + win / 2;
                let mut i = lo;
                while i + win < end {
                    let s0 = pcm[i] as f64;
                    let s1 = pcm[i + win] as f64;
                    e += s1 * s1 - s0 * s0;
                    i += 1;
                    if e < best_e {
                        best_e = e;
                        best_pos = i + win / 2;
                    }
                }
            }
            let _ = best_e;
            chunks.push((start, best_pos));
            start = best_pos;
        }
        chunks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_table_pos0_is_identity() {
        let mut t = Vec::new();
        rope_table(4, 8, 10000.0, &mut t);
        assert_eq!(t.len(), 32);
        for e in 0..4 {
            assert!((t[e] - 1.0).abs() < 1e-6);
            assert!(t[4 + e].abs() < 1e-6);
        }
        assert!((t[8] - 1.0f32.cos()).abs() < 1e-6);
        assert!((t[12] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn resolve_transcript_style_supports_verbatim_clean_and_aliases() {
        let styles = vec![
            (String::from("verbatim"), 101usize),
            (String::from("clean"), 102usize),
        ];
        assert_eq!(resolve_transcript_style(&styles, 101, None), Ok(101));
        assert_eq!(resolve_transcript_style(&styles, 101, Some("")), Ok(101));
        assert_eq!(resolve_transcript_style(&styles, 101, Some("verbatim")), Ok(101));
        assert_eq!(resolve_transcript_style(&styles, 101, Some("clean")), Ok(102));
        assert_eq!(resolve_transcript_style(&styles, 101, Some("CLEAN")), Ok(102));
        assert_eq!(resolve_transcript_style(&styles, 101, Some("clean_verbatim")), Ok(102));
        assert_eq!(resolve_transcript_style(&styles, 101, Some("clean-verbatim")), Ok(102));
        let err = resolve_transcript_style(&styles, 101, Some("formal")).unwrap_err();
        assert!(err.contains("unsupported transcript style"), "{}", err);

        // Also works if a GGUF labels the token "clean_verbatim" instead of "clean".
        let styles_cv = vec![
            (String::from("verbatim"), 201usize),
            (String::from("clean_verbatim"), 202usize),
        ];
        assert_eq!(resolve_transcript_style(&styles_cv, 201, Some("clean")), Ok(202));
    }
}
