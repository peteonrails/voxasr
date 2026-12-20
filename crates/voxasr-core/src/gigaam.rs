//! GigaAM v3 (Salute Developers) RNN-T model definition: a log-mel
//! frontend (torchaudio's MelSpectrogram, not centered, with the window
//! and filterbank stored in the file), a Conformer encoder with 4x
//! subsampling by two strided 1-D convs, rotary position embeddings applied
//! to the attention input before the query and key projections, and a
//! LayerNorm conv module, then the RNN-T head shared with Parakeet
//! (`tdt.rs` with a single duration of 0).
//!
//! Math from GigaAM's public reference implementation (MIT,
//! salute-developers/GigaAM: `encoder.py`, `preprocess.py`,
//! `decoder.py`, `decoding.py`); tensor names and shapes from the GGUF
//! file (`stt.gigaam.*` keys).

use crate::gguf::{Gguf, TensorSource};
use crate::load::{self, host, key_usize, mat, mat_from, vecw};
use crate::ops::{conv_len, Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};
use crate::parakeet;
use crate::tdt::{HeadDims, TdtHead};

/// The log-mel frontend: frames of `n_fft` samples every `hop` samples,
/// not centered (frame t covers samples t * hop .. t * hop + n_fft), times
/// the file's window, power spectrum, the file's mel filterbank, then
/// ln(clamp(x, lo, hi)).
pub struct TorchMel {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop: usize,
    pub n_mels: usize,
    n_bins: usize,
    window: Vec<f64>,
    /// [n_mels][n_bins].
    filters: Vec<f32>,
    band_lo: Vec<usize>,
    band_hi: Vec<usize>,
    clamp: (f64, f64),
    dft: Dft,
}

/// A complex DFT of size n = 2^a * m (m odd): m radix-2 FFTs of size 2^a
/// over the decimated sequences x[r + m j], combined by a direct DFT of
/// size m per output bin (mixed-radix Cooley-Tukey, decimation in time).
pub(crate) struct Dft {
    n: usize,
    m: usize,
    p: usize,
    cos_n: Vec<f64>,
    sin_n: Vec<f64>,
    bitrev: Vec<usize>,
}

impl Dft {
    pub(crate) fn new(n: usize) -> Dft {
        let mut p = 1;
        while n % (2 * p) == 0 {
            p *= 2;
        }
        let m = n / p;
        let mut cos_n = vec![0.0f64; n];
        let mut sin_n = vec![0.0f64; n];
        for i in 0..n {
            let a = -2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
            cos_n[i] = a.cos();
            sin_n[i] = a.sin();
        }
        let mut bits = 0;
        while (1usize << bits) < p {
            bits += 1;
        }
        let mut bitrev = vec![0usize; p];
        for (i, b) in bitrev.iter_mut().enumerate() {
            let mut r = 0;
            for j in 0..bits {
                if (i >> j) & 1 == 1 {
                    r |= 1 << (bits - 1 - j);
                }
            }
            *b = r;
        }
        Dft { n, m, p, cos_n, sin_n, bitrev }
    }

    /// Power |X_k|^2 of the real input `x` (n values) for bins 0..=n/2.
    /// `re`/`im` are scratch of n values each.
    pub(crate) fn power(&self, x: &[f64], re: &mut [f64], im: &mut [f64], out: &mut [f64]) {
        let (n, m, p) = (self.n, self.m, self.p);
        // Sub-FFT r (of x[r + m j], j < p) in re/im[r * p .. (r + 1) * p].
        for r in 0..m {
            let (sr, si) = (&mut re[r * p..(r + 1) * p], &mut im[r * p..(r + 1) * p]);
            for j in 0..p {
                sr[self.bitrev[j]] = x[r + m * j];
                si[j] = 0.0;
            }
            let mut size = 2;
            while size <= p {
                let half = size / 2;
                let step = n / size;
                let mut start = 0;
                while start < p {
                    for k in 0..half {
                        let (wr, wi) = (self.cos_n[k * step], self.sin_n[k * step]);
                        let (a, b) = (start + k, start + k + half);
                        let tr = sr[b] * wr - si[b] * wi;
                        let ti = sr[b] * wi + si[b] * wr;
                        sr[b] = sr[a] - tr;
                        si[b] = si[a] - ti;
                        sr[a] += tr;
                        si[a] += ti;
                    }
                    start += size;
                }
                size *= 2;
            }
        }
        // X_k = sum_r W_n^{r k} F_r[k mod p].
        for (k, o) in out.iter_mut().enumerate().take(n / 2 + 1) {
            let (mut ar, mut ai) = (0.0f64, 0.0f64);
            for r in 0..m {
                let (fr, fi) = (re[r * p + k % p], im[r * p + k % p]);
                let tw = (r * k) % n;
                let (wr, wi) = (self.cos_n[tw], self.sin_n[tw]);
                ar += fr * wr - fi * wi;
                ai += fr * wi + fi * wr;
            }
            *o = ar * ar + ai * ai;
        }
    }
}

impl TorchMel {
    /// From `window` (win_length values, centered in n_fft) and `filters`
    /// ([n_mels][n_fft / 2 + 1]).
    pub fn new(sample_rate: usize, n_fft: usize, hop: usize, window: &[f32], filters: Vec<f32>, n_mels: usize, clamp: (f64, f64)) -> Result<TorchMel, String> {
        let n_bins = n_fft / 2 + 1;
        if n_fft < 4 || window.len() > n_fft || filters.len() != n_mels * n_bins || hop == 0 {
            return Err(String::from("mel: bad frontend shapes"));
        }
        let mut w = vec![0.0f64; n_fft];
        let off = (n_fft - window.len()) / 2;
        for (i, &v) in window.iter().enumerate() {
            w[off + i] = v as f64;
        }
        let mut band_lo = vec![0usize; n_mels];
        let mut band_hi = vec![0usize; n_mels];
        for m in 0..n_mels {
            let row = &filters[m * n_bins..(m + 1) * n_bins];
            let lo = row.iter().position(|&v| v != 0.0).unwrap_or(0);
            let hi = row.iter().rposition(|&v| v != 0.0).map(|i| i + 1).unwrap_or(0);
            band_lo[m] = lo.min(hi);
            band_hi[m] = hi;
        }
        Ok(TorchMel { sample_rate, n_fft, hop, n_mels, n_bins, window: w, filters, band_lo, band_hi, clamp, dft: Dft::new(n_fft) })
    }

    /// Frames for `n` samples: (n - n_fft) / hop + 1, or 0 below n_fft.
    pub fn n_frames(&self, n: usize) -> usize {
        if n < self.n_fft {
            0
        } else {
            (n - self.n_fft) / self.hop + 1
        }
    }

    /// Features as [n_frames][n_mels].
    pub fn compute(&self, audio: &[f32], out: &mut [f32], par: &dyn crate::par::Parallel) {
        let frames = self.n_frames(audio.len());
        let (n_fft, n_mels, n_bins) = (self.n_fft, self.n_mels, self.n_bins);
        let frame = |first: usize, chunk: &mut [f32]| {
            let mut x = vec![0.0f64; n_fft];
            let mut re = vec![0.0f64; n_fft];
            let mut im = vec![0.0f64; n_fft];
            let mut power = vec![0.0f64; n_bins];
            for (r, row) in chunk.chunks_mut(n_mels).enumerate() {
                let s0 = (first + r) * self.hop;
                for k in 0..n_fft {
                    x[k] = (audio[s0 + k] as f64) * self.window[k];
                }
                self.dft.power(&x, &mut re, &mut im, &mut power);
                for m in 0..n_mels {
                    let mut acc = 0.0f64;
                    for b in self.band_lo[m]..self.band_hi[m] {
                        acc += (self.filters[m * n_bins + b] as f64) * power[b];
                    }
                    row[m] = acc.clamp(self.clamp.0, self.clamp.1).ln() as f32;
                }
            }
        };
        let parts = par.threads().min(frames / 8 + 1);
        crate::par::rows_mut(par, &mut out[..frames * n_mels], n_mels, frames, parts, &frame);
    }
}

pub struct Norm {
    pub gamma: Weight,
    pub beta: Weight,
}

/// One GigaAM conformer layer (every linear layer has a bias).
pub struct Layer {
    pub norm_ff1: Norm,
    pub ff1_up: Weight,
    pub ff1_up_b: Weight,
    pub ff1_down: Weight,
    pub ff1_down_b: Weight,
    pub norm_attn: Norm,
    /// q and k projections stacked, [2d][d], applied to the rotated input.
    pub qk: Weight,
    pub qk_b: Weight,
    pub v: Weight,
    pub v_b: Weight,
    pub out: Weight,
    pub out_b: Weight,
    pub norm_conv: Norm,
    pub pw1: Weight,
    pub pw1_b: Weight,
    pub dw: Weight,
    pub dw_b: Weight,
    pub conv_ln: Norm,
    pub pw2: Weight,
    pub pw2_b: Weight,
    pub norm_ff2: Norm,
    pub ff2_up: Weight,
    pub ff2_up_b: Weight,
    pub ff2_down: Weight,
    pub ff2_down_b: Weight,
    pub norm_out: Norm,
}

pub struct Encoder {
    pub d_model: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub kconv: usize,
    pub n_mels: usize,
    /// Subsampling conv kernel width (stride 2, padding (k - 1) / 2).
    pub sub_k: usize,
    /// The two subsampling convs as matrices over unfolded input,
    /// [d][k * c_in] with columns ordered (tap, channel).
    pub sub_w: [Weight; 2],
    pub sub_b: [Weight; 2],
    /// Rotary base (GigaAM passes `pos_emb_max_len` when no `rope_base` is set).
    pub rope_base: f64,
    pub layers: Vec<Layer>,
}

/// Activation buffers for clips up to `cap_mel` mel frames.
pub struct Plan {
    pub arena: ArenaId,
    pub cap_mel: usize,
    pub cap_t: usize,
    pub mel: Buf,
    pub unf: Buf,
    pub s1: Buf,
    pub x: Buf,
    pub x2: Buf,
    pub h: Buf,
    pub hr: Buf,
    pub big: Buf,
    pub qk: Buf,
    pub att: Buf,
    pub glu: Buf,
    pub cv: Buf,
    /// RoPE table [cap_t][dk] (see `rope_table`), written by the session.
    pub rope: Buf,
}

pub struct GigaAm {
    pub frontend: TorchMel,
    pub encoder: Encoder,
    pub joint_enc_w: Weight,
    pub joint_enc_b: Weight,
    pub head: TdtHead,
    pub vocab: Vec<String>,
}

impl Encoder {
    fn sub_len(&self, n: usize) -> usize {
        conv_len(n, self.sub_k, 2, (self.sub_k - 1) / 2)
    }

    /// Encoder frames for `n_mel` mel frames.
    pub fn out_len(&self, n_mel: usize) -> usize {
        self.sub_len(self.sub_len(n_mel))
    }

    pub fn plan(&self, ops: &mut dyn Ops, cap_mel: usize) -> Result<Plan, EngineError> {
        let (d, k) = (self.d_model, self.sub_k);
        let t1 = self.sub_len(cap_mel);
        let t = self.sub_len(t1).max(1);
        let dk = d / self.heads;
        let wide = self.d_ff.max(3 * d).max(2 * d);
        let a = ops.arena_create();
        let plan = (|| -> Result<Plan, EngineError> {
            Ok(Plan {
                arena: a,
                cap_mel,
                cap_t: t,
                mel: ops.buffer(a, cap_mel * self.n_mels)?,
                unf: ops.buffer(a, (t1 * k * self.n_mels).max(t * k * d))?,
                s1: ops.buffer(a, t1 * d)?,
                x: ops.buffer(a, t * d)?,
                x2: ops.buffer(a, t * d)?,
                h: ops.buffer(a, t * d)?,
                hr: ops.buffer(a, t * d)?,
                big: ops.buffer(a, t * wide)?,
                qk: ops.buffer(a, t * 2 * d)?,
                att: ops.buffer(a, t * d)?,
                glu: ops.buffer(a, t * d)?,
                cv: ops.buffer(a, t * d)?,
                rope: ops.buffer(a, t * dk)?,
            })
        })();
        if plan.is_err() {
            ops.arena_free(a);
        }
        plan
    }

    /// The RoPE table for positions 0..t as [t][dk]: dk/2 cosines then dk/2
    /// sines of position * base^(-2e/dk), in f32 as GigaAM computes them.
    pub fn rope_table(&self, t: usize, out: &mut Vec<f32>) {
        let dk = self.d_model / self.heads;
        let half = dk / 2;
        out.clear();
        out.resize(t * dk, 0.0);
        let mut inv = vec![0.0f32; half];
        for (e, v) in inv.iter_mut().enumerate() {
            *v = 1.0 / (self.rope_base as f32).powf((2 * e) as f32 / dk as f32);
        }
        for i in 0..t {
            for e in 0..half {
                let a = (i as f32) * inv[e];
                out[i * dk + e] = a.cos();
                out[i * dk + half + e] = a.sin();
            }
        }
    }

    /// Queue the encoder over the `n_mel` frames in `plan.mel` (and the RoPE
    /// table in `plan.rope`). Returns T and the buffer holding [T][d].
    pub fn run(&self, ops: &mut dyn Ops, plan: &Plan, n_mel: usize) -> (usize, Buf) {
        let (d, k) = (self.d_model, self.sub_k);
        let pad = (k - 1) / 2;
        // Subsampling: two strided convs, each an unfold and a product, ReLU.
        // The unfolded columns are rounded to binary16, as ggml's im2col
        // does: transcribe.cpp 0.5.2's transcripts match only with it
        // (measured on near-tie clips, see PROGRESS.md).
        let t1 = self.sub_len(n_mel);
        ops.unfold1d(plan.mel, plan.unf, n_mel, self.n_mels, k, 2, pad, true);
        ops.matmul(plan.unf, &self.sub_w[0], Some(&self.sub_b[0]), plan.s1, t1, Act::Relu, 0.0);
        let t = self.sub_len(t1);
        ops.unfold1d(plan.s1, plan.unf, t1, d, k, 2, pad, true);
        ops.matmul(plan.unf, &self.sub_w[1], Some(&self.sub_b[1]), plan.x, t, Act::Relu, 0.0);
        let dk = d / self.heads;
        let eps = 1e-5;
        let (mut cur, mut other) = (plan.x, plan.x2);
        for l in &self.layers {
            // Feed-forward 1 (half step).
            ops.layer_norm(cur, plan.h, t, d, &l.norm_ff1.gamma, &l.norm_ff1.beta, eps);
            ops.matmul(plan.h, &l.ff1_up, Some(&l.ff1_up_b), plan.big, t, Act::Silu, 0.0);
            ops.matmul(plan.big, &l.ff1_down, Some(&l.ff1_down_b), cur, t, Act::None, 0.5);
            // Self-attention: RoPE on the input of the q and k projections.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_attn.gamma, &l.norm_attn.beta, eps);
            ops.rope(plan.h, plan.hr, t, self.heads, dk, plan.rope);
            ops.matmul(plan.hr, &l.qk, Some(&l.qk_b), plan.qk, t, Act::None, 0.0);
            ops.matmul(plan.h, &l.v, Some(&l.v_b), plan.att, t, Act::None, 0.0);
            ops.copy_cols(plan.qk, plan.big, t, 2 * d, 2 * d, 3 * d, 0);
            ops.copy_cols(plan.att, plan.big, t, d, d, 3 * d, 2 * d);
            ops.attention(plan.big, plan.att, t, self.heads, dk, None);
            ops.matmul(plan.att, &l.out, Some(&l.out_b), cur, t, Act::None, 1.0);
            // Convolution module.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_conv.gamma, &l.norm_conv.beta, eps);
            ops.matmul(plan.h, &l.pw1, Some(&l.pw1_b), plan.big, t, Act::None, 0.0);
            ops.glu(plan.big, plan.glu, t, d);
            ops.dwconv1d(plan.glu, plan.cv, t, d, &l.dw, Some(&l.dw_b), (self.kconv - 1) / 2);
            ops.layer_norm(plan.cv, plan.glu, t, d, &l.conv_ln.gamma, &l.conv_ln.beta, eps);
            ops.activate(plan.glu, plan.cv, t * d, Act::Silu);
            ops.matmul(plan.cv, &l.pw2, Some(&l.pw2_b), cur, t, Act::None, 1.0);
            // Feed-forward 2 (half step).
            ops.layer_norm(cur, plan.h, t, d, &l.norm_ff2.gamma, &l.norm_ff2.beta, eps);
            ops.matmul(plan.h, &l.ff2_up, Some(&l.ff2_up_b), plan.big, t, Act::Silu, 0.0);
            ops.matmul(plan.big, &l.ff2_down, Some(&l.ff2_down_b), cur, t, Act::None, 0.5);
            ops.layer_norm(cur, other, t, d, &l.norm_out.gamma, &l.norm_out.beta, eps);
            std::mem::swap(&mut cur, &mut other);
        }
        (t, cur)
    }
}

impl GigaAm {
    /// One encoder frame in milliseconds as (numerator, denominator):
    /// 4 x hop / sample rate (40 ms).
    pub fn frame_ms(&self) -> (i64, i64) {
        ((4 * self.frontend.hop * 1000) as i64, self.frontend.sample_rate.max(1) as i64)
    }
}

fn norm(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, prefix: &str, d: usize) -> Result<Norm, String> {
    let n = load::norm(g, src, ops, prefix, d)?;
    Ok(Norm { gamma: n.gamma, beta: n.beta })
}

/// A 1-D conv weight (GGUF dims [k, c_in, c_out], i.e. torch's
/// [c_out][c_in][k]) as a matrix over unfolded input, [c_out][k * c_in].
fn conv1d_matrix(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, k: usize, c_in: usize, c_out: usize) -> Result<Weight, String> {
    let w = host(g, src, name, &[k as u64, c_in as u64, c_out as u64])?;
    let mut m = vec![0.0f32; c_out * k * c_in];
    for o in 0..c_out {
        for ch in 0..c_in {
            for q in 0..k {
                m[o * k * c_in + q * c_in + ch] = w[(o * c_in + ch) * k + q];
            }
        }
    }
    ops.weight_f32(&m, c_out, k * c_in).map_err(|e| format!("{}: {}", name, e))
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, host_head: bool, par: &dyn crate::par::Parallel) -> Result<GigaAm, String> {
    if g.get_str("general.architecture")? != "gigaam" {
        return Err(String::from("not a gigaam model"));
    }
    if g.get_str("stt.gigaam.head_kind")? != "rnnt" {
        return Err(String::from("only the GigaAM RNN-T head is supported"));
    }
    let key = |k: &str| key_usize(g, &format!("stt.gigaam.{}", k));
    let (n_layers, d, heads, d_ff, kconv) = (key("encoder.n_layers")?, key("encoder.d_model")?, key("encoder.n_heads")?, key("encoder.d_ff")?, key("encoder.conv_kernel")?);
    let (sub_factor, sub_k, feat_in) = (key("encoder.subsampling_factor")?, key("encoder.subs_kernel_size")?, key("encoder.feat_in")?);
    if heads == 0 || d % heads != 0 || (d / heads) % 2 != 0 || kconv % 2 != 1 || sub_k % 2 != 1 || sub_factor != 4 {
        return Err(String::from("bad GigaAM encoder hyperparameters"));
    }
    if g.get_str("stt.gigaam.encoder.self_attention_model")? != "rotary" || g.get_str("stt.gigaam.encoder.conv_norm_type")? != "layer_norm" {
        return Err(String::from("only rotary attention with a LayerNorm conv module is supported"));
    }
    // Frontend.
    if g.get_str("stt.frontend.type")? != "mel" || g.get_bool("stt.frontend.center")? || g.get_str("stt.frontend.normalize")? != "none" || g.get_f64("stt.frontend.pre_emphasis")? != 0.0 {
        return Err(String::from("unsupported GigaAM frontend settings"));
    }
    let n_mels = key_usize(g, "stt.frontend.num_mels")?;
    let n_fft = key_usize(g, "stt.frontend.n_fft")?;
    let win = key_usize(g, "stt.frontend.win_length")?;
    let n_bins = n_fft / 2 + 1;
    if n_mels != feat_in {
        return Err(String::from("frontend mels do not match the encoder"));
    }
    let window = host(g, src, "frontend.window", &[win as u64])?;
    let filters = host(g, src, "frontend.mel_filterbank", &[n_bins as u64, n_mels as u64])?;
    let clamp = (g.get_f64("stt.frontend.log_clamp_min")?, g.get_f64("stt.frontend.log_clamp_max")?);
    let frontend = TorchMel::new(key_usize(g, "stt.frontend.sample_rate")?, n_fft, key_usize(g, "stt.frontend.hop_length")?, &window, filters, n_mels, clamp)?;

    let d64 = d as u64;
    let sub_w = [conv1d_matrix(g, src, ops, "enc.pre_encode.conv.0.weight", sub_k, feat_in, d)?, conv1d_matrix(g, src, ops, "enc.pre_encode.conv.2.weight", sub_k, d, d)?];
    let sub_b = [vecw(g, src, ops, "enc.pre_encode.conv.0.bias", d)?, vecw(g, src, ops, "enc.pre_encode.conv.2.bias", d)?];
    let mut layers = Vec::with_capacity(n_layers);
    for li in 0..n_layers {
        let p = format!("enc.blocks.{}", li);
        let n = |s: &str| format!("{}.{}", p, s);
        let qi = g.expect(&n("attn.linear_q.weight"), &[d64, d64])?;
        let ki = g.expect(&n("attn.linear_k.weight"), &[d64, d64])?;
        let mut qk_b = host(g, src, &n("attn.linear_q.bias"), &[d64])?;
        qk_b.extend_from_slice(&host(g, src, &n("attn.linear_k.bias"), &[d64])?);
        let ff = |ops: &mut dyn WeightSink, which: &str| -> Result<(Weight, Weight, Weight, Weight), String> {
            Ok((
                mat(g, src, ops, &n(&format!("{}.linear1.weight", which)), &[d64, d_ff as u64], d_ff, d)?,
                vecw(g, src, ops, &n(&format!("{}.linear1.bias", which)), d_ff)?,
                mat(g, src, ops, &n(&format!("{}.linear2.weight", which)), &[d_ff as u64, d64], d, d_ff)?,
                vecw(g, src, ops, &n(&format!("{}.linear2.bias", which)), d)?,
            ))
        };
        let (ff1_up, ff1_up_b, ff1_down, ff1_down_b) = ff(ops, "ff1")?;
        let (ff2_up, ff2_up_b, ff2_down, ff2_down_b) = ff(ops, "ff2")?;
        layers.push(Layer {
            norm_ff1: norm(g, src, ops, &n("norm_ff1"), d)?,
            ff1_up,
            ff1_up_b,
            ff1_down,
            ff1_down_b,
            norm_attn: norm(g, src, ops, &n("norm_attn"), d)?,
            qk: mat_from(g, src, ops, &n("attn.qk"), &[qi, ki], 2 * d, d)?,
            qk_b: ops.weight_f32(&qk_b, 1, 2 * d).map_err(|e| format!("{}: {}", n("attn.qk bias"), e))?,
            v: mat(g, src, ops, &n("attn.linear_v.weight"), &[d64, d64], d, d)?,
            v_b: vecw(g, src, ops, &n("attn.linear_v.bias"), d)?,
            out: mat(g, src, ops, &n("attn.linear_out.weight"), &[d64, d64], d, d)?,
            out_b: vecw(g, src, ops, &n("attn.linear_out.bias"), d)?,
            norm_conv: norm(g, src, ops, &n("norm_conv"), d)?,
            pw1: mat(g, src, ops, &n("conv.pointwise1.weight"), &[1, d64, 2 * d64], 2 * d, d)?,
            pw1_b: vecw(g, src, ops, &n("conv.pointwise1.bias"), 2 * d)?,
            dw: mat(g, src, ops, &n("conv.depthwise.weight"), &[kconv as u64, 1, d64], d, kconv)?,
            dw_b: vecw(g, src, ops, &n("conv.depthwise.bias"), d)?,
            conv_ln: norm(g, src, ops, &n("conv.ln"), d)?,
            pw2: mat(g, src, ops, &n("conv.pointwise2.weight"), &[1, d64, d64], d, d)?,
            pw2_b: vecw(g, src, ops, &n("conv.pointwise2.bias"), d)?,
            norm_ff2: norm(g, src, ops, &n("norm_ff2"), d)?,
            ff2_up,
            ff2_up_b,
            ff2_down,
            ff2_down_b,
            norm_out: norm(g, src, ops, &n("norm_out"), d)?,
        });
    }
    let rope_base = match std::env::var("VOXASR_ROPE_BASE").ok().and_then(|v| v.parse::<f64>().ok()) {
        Some(b) => b,
        None => g.get_f64("stt.gigaam.encoder.rope_base").or_else(|_| g.get_f64("stt.gigaam.encoder.pos_emb_max_len"))?,
    };
    let encoder = Encoder { d_model: d, heads, d_ff, kconv, n_mels, sub_k, sub_w, sub_b, rope_base, layers };

    // RNN-T head.
    let dims = head_dims(g)?;
    if g.get_str("stt.gigaam.joint.activation")? != "relu" {
        return Err(String::from("only a relu joint is supported"));
    }
    let head = parakeet::load_head(g, src, &dims, Vec::new(), parakeet::DEFAULT_MAX_SYMBOLS, host_head, par)?;
    let jh = dims.joint_hidden;
    let joint_enc_w = mat(g, src, ops, "joint.enc.weight", &[d64, jh as u64], jh, d)?;
    let joint_enc_b = vecw(g, src, ops, "joint.enc.bias", jh)?;
    let vocab = g.get_strings("tokenizer.ggml.tokens")?;
    if vocab.len() != dims.vocab {
        return Err(String::from("vocabulary size does not match the predictor"));
    }
    Ok(GigaAm { frontend, encoder, joint_enc_w, joint_enc_b, head, vocab })
}

/// The head's sizes under the `stt.gigaam.*` keys (a plain RNN-T: the
/// joint's classes are the tokens, blank last).
pub fn head_dims(g: &Gguf) -> Result<HeadDims, String> {
    let vocab = key_usize(g, "stt.gigaam.predictor.vocab")?;
    if key_usize(g, "stt.gigaam.joint.num_classes")? != vocab {
        return Err(String::from("joint classes do not match the predictor vocabulary"));
    }
    Ok(HeadDims {
        hidden: key_usize(g, "stt.gigaam.predictor.hidden")?,
        layers: key_usize(g, "stt.gigaam.predictor.n_layers")?,
        vocab,
        joint_hidden: key_usize(g, "stt.gigaam.joint.hidden")?,
        extra: 0,
        blank: key_usize(g, "tokenizer.ggml.blank_token_id")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dft_power_matches_direct() {
        for n in [320usize, 400, 512, 12] {
            let x: Vec<f64> = (0..n).map(|i| ((i * 7919) % 97) as f64 / 97.0 - 0.5).collect();
            let dft = Dft::new(n);
            let (mut re, mut im, mut out) = (vec![0.0; n], vec![0.0; n], vec![0.0; n / 2 + 1]);
            dft.power(&x, &mut re, &mut im, &mut out);
            for k in 0..=n / 2 {
                let (mut ar, mut ai) = (0.0f64, 0.0f64);
                for (j, &v) in x.iter().enumerate() {
                    let a = -2.0 * std::f64::consts::PI * ((j * k) % n) as f64 / n as f64;
                    ar += v * a.cos();
                    ai += v * a.sin();
                }
                let want = ar * ar + ai * ai;
                assert!((out[k] - want).abs() <= 1e-9 * (1.0 + want), "n {} bin {}: {} vs {}", n, k, out[k], want);
            }
        }
    }
}
