//! GigaAM v3 & v4 (Salute Developers) RNN-T model definitions: a log-mel
//! frontend (torchaudio's MelSpectrogram, not centered, with the window
//! and filterbank stored in the file), either a Conformer encoder (v3) or a
//! multi-stage Zapformer encoder (v4: causal ConvNeXt frontend, gated QK/VG
//! attention with interleaved RoPE, RMSNorm, and temporal-mean depthwise
//! conv), then the RNN-T head shared with Parakeet (`tdt.rs` with a single
//! duration of 0).
//!
//! Math from GigaAM's public reference implementation (MIT,
//! salute-developers/GigaAM / ai-sage/GigaAM-v4); tensor names and shapes
//! from the GGUF file (`stt.gigaam.*` keys).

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

/// Activation buffers for GigaAM v3 Conformer clips up to `cap_mel` mel frames.
pub struct ConformerPlan {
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

pub struct ZapFf {
    pub in_w: Weight,
    pub in_b: Weight,
    pub out_w: Weight,
    pub out_b: Weight,
}

pub struct ZapConv {
    pub kernel: usize,
    pub in_w: Weight,
    pub in_b: Weight,
    pub dw_w: Weight,
    pub dw_b: Weight,
    pub weighted_mean: Weight,
    pub out_w: Weight,
    pub out_b: Weight,
}

pub struct ZapLayer {
    pub ff1: ZapFf,
    pub attn_in_norm: Weight,
    pub attn_qk: Weight,
    pub attn_qk_b: Weight,
    pub attn_vg: Weight,
    pub attn_vg_b: Weight,
    pub attn_out: Weight,
    pub attn_out_b: Weight,
    pub conv: Option<ZapConv>,
    pub ff2: Option<ZapFf>,
    pub out_norm: Weight,
}

pub struct ZapStage {
    pub ds: usize,
    pub dim: usize,
    pub heads: usize,
    pub qdim: usize,
    pub vdim: usize,
    pub d_ff: usize,
    pub input_scale: f32,
    pub residual_scales: Vec<f32>,
    pub proj: Weight,
    pub proj_out: Weight,
    pub layers: Vec<ZapLayer>,
}

pub struct Zapformer {
    pub d_model: usize,
    pub n_mels: usize,
    pub causal_frontend: bool,
    pub frontend_channels: [usize; 3],
    pub fe_conv_w: [Weight; 3],
    pub fe_conv_b: [Weight; 3],
    pub fe_dw_w: Weight,
    pub fe_dw_b: Weight,
    pub fe_pw1_w: Weight,
    pub fe_pw1_b: Weight,
    pub fe_pw2_w: Weight,
    pub fe_pw2_b: Weight,
    pub fe_out_w: Weight,
    pub fe_out_b: Weight,
    pub stages: Vec<ZapStage>,
    pub out_norm_w: Weight,
    pub out_norm_eps_sq: f32,
    pub rope_base: f64,
}

/// Activation buffers for GigaAM v4 Zapformer clips up to `cap_mel` mel frames.
pub struct ZapformerPlan {
    pub arena: ArenaId,
    pub cap_mel: usize,
    pub cap_t: usize,
    pub mel: Buf,
    pub unf: Buf,
    pub fe1: Buf,
    pub fe2: Buf,
    pub fe3: Buf,
    pub fe_tmp: Buf,
    pub fe_pw: Buf,
    pub enc_x: Buf,
    pub out_x: Buf,
    pub sx: Buf,
    pub bypass: Buf,
    pub lres: Buf,
    pub h: Buf,
    pub big: Buf,
    pub qk: Buf,
    pub vg: Buf,
    pub qkv: Buf,
    pub att: Buf,
    pub cv: Buf,
    /// Per-stage RoPE tables [cap_t_s][qdim].
    pub ropes: Vec<(usize, usize, Buf)>,
}

pub enum GigaEncoder {
    Conformer(Encoder),
    Zapformer(Box<Zapformer>),
}

pub enum Plan {
    Conformer(ConformerPlan),
    Zapformer(ZapformerPlan),
}

impl Plan {
    pub fn arena(&self) -> ArenaId {
        match self {
            Plan::Conformer(p) => p.arena,
            Plan::Zapformer(p) => p.arena,
        }
    }

    pub fn cap_mel(&self) -> usize {
        match self {
            Plan::Conformer(p) => p.cap_mel,
            Plan::Zapformer(p) => p.cap_mel,
        }
    }

    pub fn mel(&self) -> Buf {
        match self {
            Plan::Conformer(p) => p.mel,
            Plan::Zapformer(p) => p.mel,
        }
    }
}

pub struct GigaAm {
    pub frontend: TorchMel,
    pub encoder: GigaEncoder,
    pub joint_enc_w: Weight,
    pub joint_enc_b: Weight,
    pub head: TdtHead,
    pub vocab: Vec<String>,
}

impl GigaEncoder {
    pub fn out_len(&self, n_mel: usize) -> usize {
        match self {
            GigaEncoder::Conformer(e) => e.out_len(n_mel),
            GigaEncoder::Zapformer(z) => z.out_len(n_mel),
        }
    }

    pub fn plan(&self, ops: &mut dyn Ops, cap_mel: usize) -> Result<Plan, EngineError> {
        match self {
            GigaEncoder::Conformer(e) => Ok(Plan::Conformer(e.plan(ops, cap_mel)?)),
            GigaEncoder::Zapformer(z) => Ok(Plan::Zapformer(z.plan(ops, cap_mel)?)),
        }
    }

    pub fn init_plan(&self, ops: &mut dyn Ops, plan: &Plan, scratch: &mut Vec<f32>) -> Result<(), EngineError> {
        match (self, plan) {
            (GigaEncoder::Conformer(e), Plan::Conformer(p)) => {
                e.rope_table(p.cap_t, scratch);
                ops.write(p.rope, scratch)
            }
            (GigaEncoder::Zapformer(z), Plan::Zapformer(p)) => {
                for &(t_s, qdim, buf) in &p.ropes {
                    rope_table_for(t_s, qdim, z.rope_base, scratch);
                    ops.write(buf, scratch)?;
                }
                Ok(())
            }
            _ => Err(EngineError::Failed(String::from("gigaam: mismatched encoder plan"))),
        }
    }

    pub fn run(&self, ops: &mut dyn Ops, plan: &Plan, n_mel: usize) -> (usize, Buf) {
        match (self, plan) {
            (GigaEncoder::Conformer(e), Plan::Conformer(p)) => e.run(ops, p, n_mel),
            (GigaEncoder::Zapformer(z), Plan::Zapformer(p)) => z.run(ops, p, n_mel),
            _ => unreachable!("gigaam: mismatched encoder plan"),
        }
    }
}

fn rope_table_for(t: usize, dk: usize, base: f64, out: &mut Vec<f32>) {
    let half = dk / 2;
    out.clear();
    out.resize(t * dk, 0.0);
    let mut inv = vec![0.0f32; half];
    for (e, v) in inv.iter_mut().enumerate() {
        *v = 1.0 / (base as f32).powf((2 * e) as f32 / dk as f32);
    }
    for i in 0..t {
        for e in 0..half {
            let a = (i as f32) * inv[e];
            out[i * dk + e] = a.cos();
            out[i * dk + half + e] = a.sin();
        }
    }
}

impl Encoder {
    fn sub_len(&self, n: usize) -> usize {
        conv_len(n, self.sub_k, 2, (self.sub_k - 1) / 2)
    }

    /// Encoder frames for `n_mel` mel frames.
    pub fn out_len(&self, n_mel: usize) -> usize {
        self.sub_len(self.sub_len(n_mel))
    }

    pub fn plan(&self, ops: &mut dyn Ops, cap_mel: usize) -> Result<ConformerPlan, EngineError> {
        let (d, k) = (self.d_model, self.sub_k);
        let t1 = self.sub_len(cap_mel);
        let t = self.sub_len(t1).max(1);
        let dk = d / self.heads;
        let wide = self.d_ff.max(3 * d).max(2 * d);
        let a = ops.arena_create();
        let plan = (|| -> Result<ConformerPlan, EngineError> {
            Ok(ConformerPlan {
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
        rope_table_for(t, self.d_model / self.heads, self.rope_base, out);
    }

    /// Queue the encoder over the `n_mel` frames in `plan.mel` (and the RoPE
    /// table in `plan.rope`). Returns T and the buffer holding [T][d].
    pub fn run(&self, ops: &mut dyn Ops, plan: &ConformerPlan, n_mel: usize) -> (usize, Buf) {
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

impl Zapformer {
    fn fe_f2(&self) -> usize {
        (self.n_mels - 1) / 2
    }

    fn fe_f3(&self) -> usize {
        (self.fe_f2() - 1) / 2
    }

    pub fn out_len(&self, n_mel: usize) -> usize {
        let t2 = n_mel.div_ceil(2);
        t2.div_ceil(2)
    }

    fn max_ds(&self) -> usize {
        self.stages.iter().map(|s| s.ds).max().unwrap_or(1)
    }

    pub fn plan(&self, ops: &mut dyn Ops, cap_mel: usize) -> Result<ZapformerPlan, EngineError> {
        let [c1, c2, c3] = self.frontend_channels;
        let f1 = self.n_mels;
        let f2 = self.fe_f2();
        let f3 = self.fe_f3();
        let t1 = cap_mel;
        let t2 = t1.div_ceil(2);
        let t3 = t2.div_ceil(2).max(1);
        let max_ds = self.max_ds();
        let cap_t_pad = t3.div_ceil(max_ds) * max_ds;

        let unf_len = (t1 * f1 * 16).max(t2 * f2 * (9 * c1).div_ceil(8) * 8).max(t3 * f3 * (9 * c2).div_ceil(8) * 8);
        let mut max_sd = 0usize;
        let mut max_big = 0usize;
        let mut max_qk = 0usize;
        let mut max_vg = 0usize;
        let mut max_qkv = 0usize;
        let mut max_att = 0usize;
        for s in &self.stages {
            let t_s = cap_t_pad / s.ds;
            let dq = s.heads * s.qdim;
            let dv = s.heads * s.vdim;
            max_sd = max_sd.max(t_s * s.dim);
            max_big = max_big.max(t_s * s.d_ff.max(2 * s.dim));
            max_qk = max_qk.max(t_s * 2 * dq);
            max_vg = max_vg.max(t_s * 3 * dv);
            max_qkv = max_qkv.max(t_s * 3 * dq);
            max_att = max_att.max(t_s * dv);
        }

        let a = ops.arena_create();
        let plan = (|| -> Result<ZapformerPlan, EngineError> {
            let mut ropes = Vec::with_capacity(self.stages.len());
            for s in &self.stages {
                let t_s = cap_t_pad / s.ds;
                ropes.push((t_s, s.qdim, ops.buffer(a, t_s * s.qdim)?));
            }
            Ok(ZapformerPlan {
                arena: a,
                cap_mel,
                cap_t: t3,
                mel: ops.buffer(a, cap_mel * self.n_mels)?,
                unf: ops.buffer(a, unf_len)?,
                fe1: ops.buffer(a, t1 * f1 * c1)?,
                fe2: ops.buffer(a, t2 * f2 * c2)?,
                fe3: ops.buffer(a, t3 * f3 * c3)?,
                fe_tmp: ops.buffer(a, t3 * f3 * c3)?,
                fe_pw: ops.buffer(a, t3 * f3 * (3 * c3))?,
                enc_x: ops.buffer(a, cap_t_pad * self.d_model)?,
                out_x: ops.buffer(a, t3 * self.d_model)?,
                sx: ops.buffer(a, max_sd)?,
                bypass: ops.buffer(a, max_sd)?,
                lres: ops.buffer(a, max_sd)?,
                h: ops.buffer(a, max_sd)?,
                big: ops.buffer(a, max_big)?,
                qk: ops.buffer(a, max_qk)?,
                vg: ops.buffer(a, max_vg)?,
                qkv: ops.buffer(a, max_qkv)?,
                att: ops.buffer(a, max_att)?,
                cv: ops.buffer(a, max_sd)?,
                ropes,
            })
        })();
        if plan.is_err() {
            ops.arena_free(a);
        }
        plan
    }

    pub fn run(&self, ops: &mut dyn Ops, plan: &ZapformerPlan, n_mel: usize) -> (usize, Buf) {
        let [c1, c2, c3] = self.frontend_channels;
        let f1 = self.n_mels;
        let f2 = self.fe_f2();
        let f3 = self.fe_f3();
        let t1 = n_mel;
        let t2 = t1.div_ceil(2);
        let t3 = t2.div_ceil(2);

        let (pad1_t_top, pad1_t_bot) = if self.causal_frontend { (2, 0) } else { (1, 1) };
        ops.unfold2d(plan.mel, plan.unf, t1, f1, 1, 1, pad1_t_top, pad1_t_bot, 1, 1);
        ops.matmul(plan.unf, &self.fe_conv_w[0], Some(&self.fe_conv_b[0]), plan.fe1, t1 * f1, Act::Silu, 0.0);

        ops.unfold2d(plan.fe1, plan.unf, t1, f1, c1, 2, 1, 1, 0, 0);
        ops.matmul(plan.unf, &self.fe_conv_w[1], Some(&self.fe_conv_b[1]), plan.fe2, t2 * f2, Act::Silu, 0.0);

        ops.unfold2d(plan.fe2, plan.unf, t2, f2, c2, 2, 1, 1, 0, 0);
        ops.matmul(plan.unf, &self.fe_conv_w[2], Some(&self.fe_conv_b[2]), plan.fe3, t3 * f3, Act::Silu, 0.0);

        // ConvNeXt block: residual + pw2(silu(pw1(dw(x)))).
        ops.dwconv2d_k3(plan.fe3, plan.fe_tmp, t3, f3, c3, pad1_t_top, 1, &self.fe_dw_w, &self.fe_dw_b);
        ops.matmul(plan.fe_tmp, &self.fe_pw1_w, Some(&self.fe_pw1_b), plan.fe_pw, t3 * f3, Act::Silu, 0.0);
        ops.matmul(plan.fe_pw, &self.fe_pw2_w, Some(&self.fe_pw2_b), plan.fe3, t3 * f3, Act::None, 1.0);

        // [t3, f3, c3] -> [t3, c3, f3] to match PyTorch's x.transpose(1, 2).flatten(2).
        ops.transpose_last2(plan.fe3, plan.fe_tmp, t3, f3, c3);
        ops.matmul(plan.fe_tmp, &self.fe_out_w, Some(&self.fe_out_b), plan.enc_x, t3, Act::None, 0.0);

        let eps = 1e-6f32;
        for (si, s) in self.stages.iter().enumerate() {
            let t_s = if s.ds == 1 {
                t3
            } else {
                let t_pad = t3.div_ceil(s.ds) * s.ds;
                if t_pad > t3 {
                    let tail = plan.enc_x.view(t3 * self.d_model);
                    ops.scale_add(tail, tail, tail, (t_pad - t3) * self.d_model, 0.0, 0.0);
                }
                t_pad / s.ds
            };
            let n_s = t_s * s.dim;
            let dq = s.heads * s.qdim;
            let dv = s.heads * s.vdim;
            let rope_buf = plan.ropes[si].2;

            ops.matmul(plan.enc_x, &s.proj, None, plan.sx, t_s, Act::None, 0.0);
            ops.scale_add(plan.sx, plan.sx, plan.bypass, n_s, s.residual_scales[0], 0.0);
            ops.scale_add(plan.sx, plan.sx, plan.sx, n_s, s.input_scale, 0.0);

            for (li, l) in s.layers.iter().enumerate() {
                // Save layer input: qk_in_proj reads the pre-FF1 residual.
                ops.scale_add(plan.sx, plan.sx, plan.lres, n_s, 1.0, 0.0);

                // FF1.
                ops.matmul(plan.sx, &l.ff1.in_w, Some(&l.ff1.in_b), plan.big, t_s, Act::Silu, 0.0);
                ops.matmul(plan.big, &l.ff1.out_w, Some(&l.ff1.out_b), plan.sx, t_s, Act::None, 1.0);

                // Gated self-attention with interleaved RoPE on Q and K.
                ops.rms_norm(plan.lres, plan.h, t_s, s.dim, &l.attn_in_norm, eps);
                ops.matmul(plan.h, &l.attn_qk, Some(&l.attn_qk_b), plan.qk, t_s, Act::None, 0.0);
                ops.rope_interleaved(plan.qk, plan.qk, t_s, 2 * s.heads, s.qdim, rope_buf);
                ops.matmul(plan.sx, &l.attn_vg, Some(&l.attn_vg_b), plan.vg, t_s, Act::None, 0.0);
                ops.gated_mul(plan.vg, plan.vg, plan.att, t_s, dv, 3 * dv, 3 * dv, dv);
                ops.copy_cols(plan.qk, plan.qkv, t_s, 2 * dq, 2 * dq, 3 * dq, 0);
                ops.copy_cols(plan.att, plan.qkv, t_s, dv, dv, 3 * dq, 2 * dq);
                ops.attention(plan.qkv, plan.att, t_s, s.heads, s.qdim, None);
                ops.gated_mul(plan.att, plan.vg, plan.att, t_s, dv, dv, 3 * dv, 2 * dv);
                ops.matmul(plan.att, &l.attn_out, Some(&l.attn_out_b), plan.sx, t_s, Act::None, 1.0);

                // Optional convolution module (stages with conv_kernel > 0).
                if let Some(conv) = &l.conv {
                    ops.matmul(plan.sx, &conv.in_w, Some(&conv.in_b), plan.big, t_s, Act::None, 0.0);
                    ops.copy_cols(plan.big, plan.h, t_s, s.dim, 2 * s.dim, s.dim, 0);
                    ops.dwconv1d(plan.h, plan.cv, t_s, s.dim, &conv.dw_w, Some(&conv.dw_b), (conv.kernel - 1) / 2);
                    ops.temporal_mean_add(plan.h, plan.cv, t_s, s.dim, &conv.weighted_mean);
                    ops.gated_mul(plan.cv, plan.big, plan.cv, t_s, s.dim, s.dim, 2 * s.dim, s.dim);
                    ops.activate(plan.cv, plan.h, n_s, Act::Silu);
                    ops.matmul(plan.h, &conv.out_w, Some(&conv.out_b), plan.sx, t_s, Act::None, 1.0);
                }

                // Optional FF2.
                if let Some(ff2) = &l.ff2 {
                    ops.matmul(plan.sx, &ff2.in_w, Some(&ff2.in_b), plan.big, t_s, Act::Silu, 0.0);
                    ops.matmul(plan.big, &ff2.out_w, Some(&ff2.out_b), plan.sx, t_s, Act::None, 1.0);
                }

                // norm(residual + 0.25 * (x - residual)) = norm(0.75 * residual + 0.25 * x).
                ops.scale_add(plan.lres, plan.sx, plan.h, n_s, 0.75, 0.25);
                ops.rms_norm(plan.h, plan.sx, t_s, s.dim, &l.out_norm, eps);
                ops.scale_add(plan.bypass, plan.sx, plan.bypass, n_s, 1.0, s.residual_scales[li + 1]);
            }

            ops.matmul(plan.bypass, &s.proj_out, None, plan.enc_x, t_s, Act::None, 1.0);
        }

        ops.rms_norm(plan.enc_x, plan.out_x, t3, self.d_model, &self.out_norm_w, self.out_norm_eps_sq);
        (t3, plan.out_x)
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

/// A 3x3 2-D conv weight (GGUF dims [3, 3, c_in, c_out], i.e. torch's
/// [c_out][c_in][3][3]) as a matrix over 2-D unfolded input, [c_out][9 * c_in]
/// with columns ordered ((kt * 3 + kf) * c_in + ch).
fn conv2d_k3_matrix(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, name: &str, c_in: usize, c_out: usize) -> Result<Weight, String> {
    let w = host(g, src, name, &[3, 3, c_in as u64, c_out as u64])?;
    let row_w = (9 * c_in).div_ceil(8) * 8;
    let mut m = vec![0.0f32; c_out * row_w];
    for o in 0..c_out {
        for ch in 0..c_in {
            for kt in 0..3 {
                for kf in 0..3 {
                    m[o * row_w + (kt * 3 + kf) * c_in + ch] = w[((o * c_in + ch) * 3 + kt) * 3 + kf];
                }
            }
        }
    }
    ops.weight_f32(&m, c_out, row_w).map_err(|e| format!("{}: {}", name, e))
}

fn usize_arr(g: &Gguf, key: &str) -> Result<Vec<usize>, String> {
    let v = g.get_ints(key)?;
    v.into_iter().map(|x| usize::try_from(x).map_err(|_| format!("negative integer in {}", key))).collect()
}

fn load_zapformer(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, feat_in: usize, d_model: usize) -> Result<Zapformer, String> {
    let causal_frontend = g.get_bool("stt.gigaam.encoder.causal_frontend")?;
    let fe_ch = usize_arr(g, "stt.gigaam.encoder.frontend_channels")?;
    if fe_ch.len() != 3 {
        return Err(String::from("zapformer: expected 3 frontend_channels"));
    }
    let frontend_channels = [fe_ch[0], fe_ch[1], fe_ch[2]];
    let [c1, c2, c3] = frontend_channels;
    let f2 = (feat_in - 1) / 2;
    let f3 = (f2 - 1) / 2;
    let fe_out_in = c3 * f3;

    let fe_conv_w = [
        conv2d_k3_matrix(g, src, ops, "enc.frontend.conv.0.weight", 1, c1)?,
        conv2d_k3_matrix(g, src, ops, "enc.frontend.conv.1.weight", c1, c2)?,
        conv2d_k3_matrix(g, src, ops, "enc.frontend.conv.2.weight", c2, c3)?,
    ];
    let fe_conv_b = [
        vecw(g, src, ops, "enc.frontend.conv.0.bias", c1)?,
        vecw(g, src, ops, "enc.frontend.conv.1.bias", c2)?,
        vecw(g, src, ops, "enc.frontend.conv.2.bias", c3)?,
    ];
    let fe_dw_w = mat(g, src, ops, "enc.frontend.convnext.conv.dw.weight", &[3, 3, 1, c3 as u64], c3, 9)?;
    let fe_dw_b = vecw(g, src, ops, "enc.frontend.convnext.conv.dw.bias", c3)?;
    let fe_pw1_w = mat(g, src, ops, "enc.frontend.convnext.conv.pw1.weight", &[1, 1, c3 as u64, (3 * c3) as u64], 3 * c3, c3)?;
    let fe_pw1_b = vecw(g, src, ops, "enc.frontend.convnext.conv.pw1.bias", 3 * c3)?;
    let fe_pw2_w = mat(g, src, ops, "enc.frontend.convnext.conv.pw2.weight", &[1, 1, (3 * c3) as u64, c3 as u64], c3, 3 * c3)?;
    let fe_pw2_b = vecw(g, src, ops, "enc.frontend.convnext.conv.pw2.bias", c3)?;
    let fe_out_w = mat(g, src, ops, "enc.frontend.out.weight", &[fe_out_in as u64, d_model as u64], d_model, fe_out_in)?;
    let fe_out_b = vecw(g, src, ops, "enc.frontend.out.bias", d_model)?;

    let stage_layers = usize_arr(g, "stt.gigaam.encoder.stage_layers")?;
    let stage_dims = usize_arr(g, "stt.gigaam.encoder.stage_dims")?;
    let stage_heads = usize_arr(g, "stt.gigaam.encoder.stage_heads")?;
    let stage_qdim = usize_arr(g, "stt.gigaam.encoder.stage_qdim")?;
    let stage_vdim = usize_arr(g, "stt.gigaam.encoder.stage_vdim")?;
    let stage_ff_mult = usize_arr(g, "stt.gigaam.encoder.stage_ff_mult")?;
    let stage_conv_k = usize_arr(g, "stt.gigaam.encoder.stage_conv_kernel")?;
    let stage_ds = usize_arr(g, "stt.gigaam.encoder.stage_downsampling")?;
    let stage_in_scales = g.get_floats("stt.gigaam.encoder.stage_input_scales")?;
    let n_stages = stage_layers.len();
    if stage_dims.len() != n_stages
        || stage_heads.len() != n_stages
        || stage_qdim.len() != n_stages
        || stage_vdim.len() != n_stages
        || stage_ff_mult.len() != n_stages
        || stage_conv_k.len() != n_stages
        || stage_ds.len() != n_stages
        || stage_in_scales.len() != n_stages
    {
        return Err(String::from("zapformer: mismatched stage metadata lengths"));
    }

    let mut stages = Vec::with_capacity(n_stages);
    for si in 0..n_stages {
        let ds = stage_ds[si];
        let dim = stage_dims[si];
        let heads = stage_heads[si];
        let qdim = stage_qdim[si];
        let vdim = stage_vdim[si];
        let d_ff = dim * stage_ff_mult[si];
        let kconv = stage_conv_k[si];
        let n_layers = stage_layers[si];
        if ds == 0 || ds > 2 || heads == 0 || qdim == 0 || qdim != vdim || !qdim.is_multiple_of(2) || (kconv > 0 && kconv % 2 != 1) {
            return Err(format!("zapformer: unsupported stage {} hyperparameters", si));
        }
        let residual_scales: Vec<f32> = g.get_floats(&format!("stt.gigaam.encoder.stage_{}.residual_scales", si))?.into_iter().map(|v| v as f32).collect();
        if residual_scales.len() != n_layers + 1 {
            return Err(format!("zapformer: stage {} residual_scales length mismatch", si));
        }
        let in_dim = d_model * ds;
        let sp = format!("enc.stages.{}", si);
        let proj = mat(g, src, ops, &format!("{}.proj.weight", sp), &[in_dim as u64, dim as u64], dim, in_dim)?;
        let proj_out = mat(g, src, ops, &format!("{}.proj_out.weight", sp), &[dim as u64, in_dim as u64], in_dim, dim)?;

        let dq = heads * qdim;
        let dv = heads * vdim;
        let dim64 = dim as u64;
        let dff64 = d_ff as u64;
        let mut layers = Vec::with_capacity(n_layers);
        for li in 0..n_layers {
            let lp = format!("{}.layers.{}", sp, li);
            let n = |s: &str| format!("{}.{}", lp, s);
            let load_ff = |ops: &mut dyn WeightSink, which: &str| -> Result<ZapFf, String> {
                Ok(ZapFf {
                    in_w: mat(g, src, ops, &n(&format!("{}.in.weight", which)), &[dim64, dff64], d_ff, dim)?,
                    in_b: vecw(g, src, ops, &n(&format!("{}.in.bias", which)), d_ff)?,
                    out_w: mat(g, src, ops, &n(&format!("{}.out.weight", which)), &[dff64, dim64], dim, d_ff)?,
                    out_b: vecw(g, src, ops, &n(&format!("{}.out.bias", which)), dim)?,
                })
            };
            let ff1 = load_ff(ops, "ff1")?;
            let attn_in_norm = vecw(g, src, ops, &n("attn.in_norm.weight"), dim)?;
            let attn_qk = mat(g, src, ops, &n("attn.qk_in.weight"), &[dim64, (2 * dq) as u64], 2 * dq, dim)?;
            let attn_qk_b = vecw(g, src, ops, &n("attn.qk_in.bias"), 2 * dq)?;
            let attn_vg = mat(g, src, ops, &n("attn.vg_in.weight"), &[dim64, (3 * dv) as u64], 3 * dv, dim)?;
            let attn_vg_b = vecw(g, src, ops, &n("attn.vg_in.bias"), 3 * dv)?;
            let attn_out = mat(g, src, ops, &n("attn.out.weight"), &[dv as u64, dim64], dim, dv)?;
            let attn_out_b = vecw(g, src, ops, &n("attn.out.bias"), dim)?;

            let conv = if kconv > 0 {
                Some(ZapConv {
                    kernel: kconv,
                    in_w: mat(g, src, ops, &n("conv_in.weight"), &[dim64, (2 * dim) as u64], 2 * dim, dim)?,
                    in_b: vecw(g, src, ops, &n("conv_in.bias"), 2 * dim)?,
                    dw_w: mat(g, src, ops, &n("conv.dw.weight"), &[kconv as u64, 1, dim64], dim, kconv)?,
                    dw_b: vecw(g, src, ops, &n("conv.dw.bias"), dim)?,
                    weighted_mean: vecw(g, src, ops, &n("conv.weighted_mean.weight"), dim)?,
                    out_w: mat(g, src, ops, &n("conv_out.weight"), &[dim64, dim64], dim, dim)?,
                    out_b: vecw(g, src, ops, &n("conv_out.bias"), dim)?,
                })
            } else {
                None
            };
            let ff2 = if kconv > 0 { Some(load_ff(ops, "ff2")?) } else { None };
            let out_norm = vecw(g, src, ops, &n("out_norm.weight"), dim)?;
            layers.push(ZapLayer { ff1, attn_in_norm, attn_qk, attn_qk_b, attn_vg, attn_vg_b, attn_out, attn_out_b, conv, ff2, out_norm });
        }
        stages.push(ZapStage { ds, dim, heads, qdim, vdim, d_ff, input_scale: stage_in_scales[si] as f32, residual_scales, proj, proj_out, layers });
    }

    let out_norm_scale = g.get_f64("stt.gigaam.encoder.out_norm.scale")? as f32;
    let out_norm_eps = g.get_f64("stt.gigaam.encoder.out_norm.eps")? as f32;
    let out_norm_w = ops.weight_f32(&vec![out_norm_scale; d_model], 1, d_model).map_err(|e| format!("out_norm.scale: {}", e))?;
    let rope_base = match std::env::var("VOXASR_ROPE_BASE").ok().and_then(|v| v.parse::<f64>().ok()) {
        Some(b) => b,
        None => g.get_f64("stt.gigaam.encoder.rope_base")?,
    };
    Ok(Zapformer {
        d_model,
        n_mels: feat_in,
        causal_frontend,
        frontend_channels,
        fe_conv_w,
        fe_conv_b,
        fe_dw_w,
        fe_dw_b,
        fe_pw1_w,
        fe_pw1_b,
        fe_pw2_w,
        fe_pw2_b,
        fe_out_w,
        fe_out_b,
        stages,
        out_norm_w,
        out_norm_eps_sq: out_norm_eps * out_norm_eps,
        rope_base,
    })
}

pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut dyn WeightSink, host_head: bool, par: &dyn crate::par::Parallel) -> Result<GigaAm, String> {
    if g.get_str("general.architecture")? != "gigaam" {
        return Err(String::from("not a gigaam model"));
    }
    if g.get_str("stt.gigaam.head_kind")? != "rnnt" {
        return Err(String::from("only the GigaAM RNN-T head is supported"));
    }
    let key = |k: &str| key_usize(g, &format!("stt.gigaam.{}", k));
    let (d, sub_factor, feat_in) = (key("encoder.d_model")?, key("encoder.subsampling_factor")?, key("encoder.feat_in")?);
    if sub_factor != 4 {
        return Err(String::from("bad GigaAM encoder subsampling_factor"));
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
    let enc_type = g.get_str("stt.gigaam.encoder.type").unwrap_or("conformer");
    let encoder = match enc_type {
        "zapformer" => GigaEncoder::Zapformer(Box::new(load_zapformer(g, src, ops, feat_in, d)?)),
        "conformer" => {
            let (n_layers, heads, d_ff, kconv, sub_k) = (key("encoder.n_layers")?, key("encoder.n_heads")?, key("encoder.d_ff")?, key("encoder.conv_kernel")?, key("encoder.subs_kernel_size")?);
            if heads == 0 || d % heads != 0 || (d / heads) % 2 != 0 || kconv % 2 != 1 || sub_k % 2 != 1 {
                return Err(String::from("bad GigaAM encoder hyperparameters"));
            }
            if g.get_str("stt.gigaam.encoder.self_attention_model")? != "rotary" || g.get_str("stt.gigaam.encoder.conv_norm_type")? != "layer_norm" {
                return Err(String::from("only rotary attention with a LayerNorm conv module is supported"));
            }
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
            GigaEncoder::Conformer(Encoder { d_model: d, heads, d_ff, kconv, n_mels, sub_k, sub_w, sub_b, rope_base, layers })
        }
        other => return Err(format!("unsupported GigaAM encoder type '{}'", other)),
    };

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
