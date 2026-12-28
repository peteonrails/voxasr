//! ECAPA-TDNN speaker embeddings: SpeechBrain's speaker-verification model
//! (`spkrec-ecapa-voxceleb`) read from a GGUF made by
//! `tools/convert/ecapa_spkrec_to_gguf.py`.
//!
//! A small model, so it runs on the host: weights go through a [`WeightSink`]
//! (the CPU loader packs them as for any model), and the forward pass calls
//! the CPU backend's products directly ([`CpuOps::matmul_host`]) on host
//! buffers, with the element-wise work as plain loops. No [`crate::ops::Ops`]
//! op is added for it.
//!
//! The math (Desplanques et al., "ECAPA-TDNN", Interspeech 2020, as
//! SpeechBrain implements it in `lobes/models/ECAPA_TDNN.py` and
//! `lobes/features.py`, Apache-2.0):
//!
//! - Fbank: centred STFT (n_fft 400, hop 160, constant zero padding of
//!   n_fft/2), periodic Hamming window, power spectrum, triangular mel
//!   filters (the GGUF's `frontend.mel_filterbank`), `10 log10(max(x,
//!   1e-10))`, then everything below `max - top_db` raised to it (the max
//!   over the whole clip), then the mean over time subtracted per mel bin.
//!   The STFT is one product: frames times a `[2 * 201][400]` matrix of the
//!   windowed cosines and sines.
//! - TDNN block: dilated conv1d with reflect padding to the same length,
//!   ReLU, BatchNorm (stored as scale and shift). Convs with k > 1 run as
//!   one product over `[T][k * C_in]` rows gathered from the padded input.
//! - SE-Res2Net block: TDNN 1x1, Res2Net (split into `scale` chunks; chunk 0
//!   passes, chunk 1 goes through conv 0, chunk j through conv j-1 after
//!   adding the previous output), TDNN 1x1, squeeze-excitation (mean over
//!   time, 1x1 + ReLU, 1x1 + sigmoid, scale channels), plus the input.
//! - MFA: the three block outputs concatenated, TDNN 1x1.
//! - Attentive statistics pooling with global context: the attention TDNN
//!   sees `[x, mean, std]`; its weight is stored split by input, so the
//!   mean and std parts are one constant vector per clip, added as a bias.
//!   tanh, 1x1 to channels, softmax over time per channel, then the
//!   weighted mean and std (`sqrt(max(var, eps))`).
//! - BatchNorm on the pooled vector (folded into `fc` by the converter),
//!   `fc` to the embedding.
//!
//! The output is the raw `fc` output, what SpeechBrain's `encode_batch` and
//! voxtype's ONNX export give; callers L2-normalise it if they want unit
//! vectors (cosine similarity is unchanged either way).

use crate::cpu::CpuOps;
use crate::gguf::{self, Gguf, TensorSource, TYPE_F16, TYPE_F32, TYPE_Q8_0};
use crate::kernels;
use crate::ops::{Act, Weight, WeightSink};
use crate::par::{rows_mut, Slots};

#[derive(Clone, Debug)]
pub struct EcapaConfig {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop: usize,
    pub win: usize,
    pub n_mels: usize,
    pub log_clamp: f32,
    pub top_db: f32,
    /// Channels of blocks 0..3 (all equal) and of the MFA layer.
    pub channels: usize,
    pub mfa_channels: usize,
    pub kernels: [usize; 4],
    pub dilations: [usize; 4],
    pub res2net_scale: usize,
    pub se_channels: usize,
    pub attention_channels: usize,
    pub asp_eps: f32,
    pub embedding_dim: usize,
}

impl EcapaConfig {
    /// Frames for `n` samples (centred STFT).
    pub fn n_frames(&self, n: usize) -> usize {
        n / self.hop + 1
    }

    /// The shortest clip, in samples: every reflect padding needs more
    /// frames than it pads.
    pub fn min_samples(&self) -> usize {
        let mut pad = 0;
        for b in 0..4 {
            pad = pad.max(self.dilations[b] * (self.kernels[b] - 1) / 2);
        }
        pad * self.hop
    }
}

/// conv -> ReLU -> BatchNorm. `w` is `[c_out][k * c_in]`, tap-major.
pub struct Tdnn {
    pub w: Weight,
    pub bias: Vec<f32>,
    pub scale: Vec<f32>,
    pub shift: Vec<f32>,
    pub k: usize,
    pub dilation: usize,
    pub c_in: usize,
    pub c_out: usize,
}

/// A matrix only ever applied to one vector per clip (squeeze-excitation,
/// the pooled statistics, `fc`): row-major f32 on the host, `[rows][cols]`.
/// A product with one row is all fixed cost on the packed path.
pub struct HostMat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

pub struct SeRes2 {
    pub tdnn1: Tdnn,
    pub res2: Vec<Tdnn>,
    pub tdnn2: Tdnn,
    pub se1: HostMat,
    pub se1_b: Vec<f32>,
    pub se2: HostMat,
    pub se2_b: Vec<f32>,
}

pub struct Ecapa {
    pub cfg: EcapaConfig,
    /// `[2 * bins][n_fft]`: windowed cosines, then windowed sines.
    pub dft: Weight,
    pub bins: usize,
    /// `[n_mels][bins]`.
    pub fbank: Weight,
    pub blk0: Tdnn,
    pub blocks: Vec<SeRes2>,
    /// `[mfa][3 * channels]`.
    pub mfa: Tdnn,
    /// The attention TDNN: `x` part `[att][mfa]`, mean and std parts as one `[att][2 * mfa]`.
    pub asp_x: Weight,
    pub asp_ms: HostMat,
    pub asp_b: Vec<f32>,
    pub asp_scale: Vec<f32>,
    pub asp_shift: Vec<f32>,
    /// `[mfa][att]`.
    pub attn: Weight,
    pub attn_b: Vec<f32>,
    /// `[emb][2 * mfa]`.
    pub fc: HostMat,
    pub fc_b: Vec<f32>,
}

/// Whether a GGUF holds an ECAPA-TDNN speaker-embedding model (architecture
/// `ecapa_tdnn` with no classifier).
pub fn is_speaker_model(g: &Gguf) -> bool {
    if g.get_str("general.architecture").unwrap_or("") != "ecapa_tdnn" {
        return false;
    }
    if let Ok(role) = g.get_str("voxasr.role") {
        return role == "speaker_embedding";
    }
    !g.tensors.iter().any(|t| t.name.starts_with("cls."))
}

fn key(g: &Gguf, k: &str) -> Result<usize, String> {
    Ok(g.get_u64(k)? as usize)
}

fn key4(g: &Gguf, k: &str, n: usize) -> Result<Vec<usize>, String> {
    let v = g.get_ints(k)?;
    if v.len() != n || v.iter().any(|&x| x <= 0) {
        return Err(format!("{}: expected {} positive values, got {:?}", k, n, v));
    }
    Ok(v.iter().map(|&x| x as usize).collect())
}

fn host(g: &Gguf, src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let i = g.expect(name, &[n as u64])?;
    gguf::to_f32(g, src, i)
}

/// Bytes per row of `cols` values of GGUF type `ty`.
fn row_bytes(ty: u32, cols: usize, name: &str) -> Result<usize, String> {
    match gguf::block_info(ty) {
        Some((qk, bs)) if cols % qk == 0 => Ok((cols / qk) * bs),
        _ => Err(format!("{}: unsupported type {} for {} columns", name, ty, cols)),
    }
}

/// Hand `rows x cols` of type `ty` (row-major bytes) to the sink.
fn upload(sink: &mut dyn WeightSink, ty: u32, bytes: &[u8], rows: usize, cols: usize, name: &str) -> Result<Weight, String> {
    let r = match ty {
        TYPE_F16 => sink.weight_f16(&[bytes], rows, cols),
        TYPE_Q8_0 => sink.weight_q8_0(&[bytes], rows, cols),
        gguf::TYPE_BF16 if cols % 2 == 0 => {
            let mut f16 = Vec::with_capacity(rows * cols * 2);
            gguf::convert_bf16_to_f16(bytes, &mut f16);
            sink.weight_f16(&[&f16], rows, cols)
        }
        t if gguf::is_q8_convertible(t) && cols % 32 == 0 => {
            let mut q8 = Vec::with_capacity(rows * (cols / 32) * 34);
            gguf::convert_to_q8_0(t, bytes, &mut q8).map_err(|e| format!("{}: {}", name, e))?;
            sink.weight_q8_0(&[&q8], rows, cols)
        }
        gguf::TYPE_Q4_K | gguf::TYPE_Q5_K | gguf::TYPE_Q6_K if cols % 256 == 0 => {
            let dt = match ty {
                gguf::TYPE_Q4_K => crate::ops::DType::Q4K,
                gguf::TYPE_Q5_K => crate::ops::DType::Q5K,
                _ => crate::ops::DType::Q6K,
            };
            sink.weight_kquant(&[bytes], rows, cols, dt)
        }
        _ => {
            let mut v = vec![0.0f32; rows * cols];
            gguf::dequant_slice(ty, bytes, &mut v).map_err(|e| format!("{}: {}", name, e))?;
            sink.weight_f32(&v, rows, cols)
        }
    };
    r.map_err(|e| format!("{}: {}", name, e))
}

/// A matrix built from several GGUF matrices `[n][k_i]` (ggml `[k_i, n]`)
/// joined along the columns: row r is row r of each in turn. All the same type.
fn mat_cols(g: &Gguf, src: &dyn TensorSource, sink: &mut dyn WeightSink, names: &[&str], n: usize, ks: &[usize]) -> Result<Weight, String> {
    let mut parts: Vec<(Vec<u8>, usize)> = Vec::new();
    let mut ty = None;
    for (name, &k) in names.iter().zip(ks) {
        let i = g.expect(name, &[k as u64, n as u64])?;
        let t = g.tensors[i].dtype;
        if *ty.get_or_insert(t) != t {
            return Err(format!("{}: type differs from {}", name, names[0]));
        }
        parts.push((g.tensor_vec(src, i)?, row_bytes(t, k, name)?));
    }
    let ty = ty.unwrap_or(TYPE_F32);
    let cols: usize = ks.iter().sum();
    if parts.len() == 1 {
        return upload(sink, ty, &parts[0].0, n, cols, names[0]);
    }
    let total: usize = parts.iter().map(|p| p.1).sum();
    let mut out = Vec::with_capacity(n * total);
    for r in 0..n {
        for (bytes, rb) in &parts {
            out.extend_from_slice(&bytes[r * rb..(r + 1) * rb]);
        }
    }
    upload(sink, ty, &out, n, cols, names[0])
}

/// Like `mat_cols`, decoded to f32 and kept on the host.
fn host_mat(g: &Gguf, src: &dyn TensorSource, names: &[&str], n: usize, ks: &[usize]) -> Result<HostMat, String> {
    let mut parts: Vec<Vec<f32>> = Vec::new();
    for (name, &k) in names.iter().zip(ks) {
        let i = g.expect(name, &[k as u64, n as u64])?;
        parts.push(gguf::to_f32(g, src, i)?);
    }
    let cols: usize = ks.iter().sum();
    let mut data = Vec::with_capacity(n * cols);
    for r in 0..n {
        for (v, &k) in parts.iter().zip(ks) {
            data.extend_from_slice(&v[r * k..(r + 1) * k]);
        }
    }
    Ok(HostMat { rows: n, cols, data })
}

/// `out = act(w . x + bias)` for one vector, rows split across threads.
fn matvec_host(ops: &mut CpuOps, name: &'static str, w: &HostMat, x: &[f32], bias: &[f32], act: Act, out: &mut [f32]) {
    let t0 = ops.clock();
    let ks = ops.ks;
    let par = ops.par.clone();
    let (n, k) = (w.rows, w.cols);
    // Under about a million multiply-adds a pool round costs more than it saves.
    let parts = par.threads().min(n * k / (1 << 20) + 1).max(1);
    rows_mut(par.as_ref(), &mut out[..n], 1, n, parts, &|first, chunk| {
        for (i, o) in chunk.iter_mut().enumerate() {
            let j = first + i;
            *o = kernels::act_ref((ks.dot)(&x[..k], &w.data[j * k..(j + 1) * k]) + bias[j], act);
        }
    });
    ops.note(name, t0);
}

/// A conv weight `[k][c_out][c_in]` (ggml `[c_in, c_out, k]`) as `[c_out][k * c_in]`.
fn conv_mat(g: &Gguf, src: &dyn TensorSource, sink: &mut dyn WeightSink, name: &str, k: usize, c_out: usize, c_in: usize) -> Result<Weight, String> {
    let i = g.expect(name, &[c_in as u64, c_out as u64, k as u64])?;
    let ty = g.tensors[i].dtype;
    let rb = row_bytes(ty, c_in, name)?;
    let bytes = g.tensor_vec(src, i)?;
    let mut out = Vec::with_capacity(bytes.len());
    for o in 0..c_out {
        for j in 0..k {
            let at = (j * c_out + o) * rb;
            out.extend_from_slice(&bytes[at..at + rb]);
        }
    }
    upload(sink, ty, &out, c_out, k * c_in, name)
}

/// A TDNN block: weight `<wname>.weight` (a conv when k > 1), `<wname>.bias`,
/// `<bn>.bn.scale`, `<bn>.bn.shift`.
#[allow(clippy::too_many_arguments)]
fn tdnn(g: &Gguf, src: &dyn TensorSource, sink: &mut dyn WeightSink, wname: &str, bn: &str, k: usize, dilation: usize, c_in: usize, c_out: usize) -> Result<Tdnn, String> {
    let w = if k > 1 {
        conv_mat(g, src, sink, &format!("{}.weight", wname), k, c_out, c_in)?
    } else {
        mat_cols(g, src, sink, &[&format!("{}.weight", wname)], c_out, &[c_in])?
    };
    Ok(Tdnn {
        w,
        bias: host(g, src, &format!("{}.bias", wname), c_out)?,
        scale: host(g, src, &format!("{}.bn.scale", bn), c_out)?,
        shift: host(g, src, &format!("{}.bn.shift", bn), c_out)?,
        k,
        dilation,
        c_in,
        c_out,
    })
}

/// Periodic Hamming window (torch.hamming_window(n, periodic=True)).
fn hamming(n: usize) -> Vec<f64> {
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        w.push(0.54 - 0.46 * (2.0 * std::f64::consts::PI * (i as f64) / (n as f64)).cos());
    }
    w
}

pub fn load(g: &Gguf, src: &dyn TensorSource, sink: &mut dyn WeightSink) -> Result<Ecapa, String> {
    if !is_speaker_model(g) {
        return Err(String::from("not an ECAPA-TDNN speaker-embedding model (ecapa_tdnn without a classifier)"));
    }
    for (k, want) in [("stt.frontend.window", "hamming_periodic"), ("stt.frontend.pad_mode", "constant"), ("stt.frontend.normalize", "sentence_mean")] {
        let v = g.get_str(k)?;
        if v != want {
            return Err(format!("{} = {} (only {} is supported)", k, v, want));
        }
    }
    let ch = key4(g, "stt.ecapa_tdnn.channels", 5)?;
    let kn = key4(g, "stt.ecapa_tdnn.kernel_sizes", 5)?;
    let dl = key4(g, "stt.ecapa_tdnn.dilations", 5)?;
    if ch[1] != ch[0] || ch[2] != ch[0] || ch[3] != ch[0] || kn[4] != 1 {
        return Err(format!("unsupported ECAPA layout: channels {:?} kernels {:?}", ch, kn));
    }
    let cfg = EcapaConfig {
        sample_rate: key(g, "stt.frontend.sample_rate")?,
        n_fft: key(g, "stt.frontend.n_fft")?,
        hop: key(g, "stt.frontend.hop_length")?,
        win: key(g, "stt.frontend.win_length")?,
        n_mels: key(g, "stt.frontend.num_mels")?,
        log_clamp: g.get_f64("stt.frontend.log_clamp_min")? as f32,
        top_db: g.get_f64("stt.frontend.top_db")? as f32,
        channels: ch[0],
        mfa_channels: ch[4],
        kernels: [kn[0], kn[1], kn[2], kn[3]],
        dilations: [dl[0], dl[1], dl[2], dl[3]],
        res2net_scale: key(g, "stt.ecapa_tdnn.res2net_scale")?,
        se_channels: key(g, "stt.ecapa_tdnn.se_channels")?,
        attention_channels: key(g, "stt.ecapa_tdnn.attention_channels")?,
        asp_eps: g.get_f64("stt.ecapa_tdnn.asp_eps")? as f32,
        embedding_dim: key(g, "stt.ecapa_tdnn.embedding_dim")?,
    };
    let c = &cfg;
    if c.win != c.n_fft || c.hop == 0 || c.n_fft < 2 || c.res2net_scale < 2 || c.channels % c.res2net_scale != 0 {
        return Err(format!("unsupported ECAPA settings: {:?}", c));
    }

    // STFT as a product: rows j < bins are w[n] cos(2 pi j n / N), rows
    // bins + j are -w[n] sin(...) (the sign does not matter for the power).
    let n = c.n_fft;
    let bins = n / 2 + 1;
    let win = hamming(n);
    let mut dft = vec![0.0f32; 2 * bins * n];
    for j in 0..bins {
        for i in 0..n {
            // (j * i) mod N keeps the angle small and exact.
            let a = 2.0 * std::f64::consts::PI * (((j * i) % n) as f64) / (n as f64);
            dft[j * n + i] = (win[i] * a.cos()) as f32;
            dft[(bins + j) * n + i] = (-win[i] * a.sin()) as f32;
        }
    }
    let dft = sink.weight_f32(&dft, 2 * bins, n).map_err(|e| format!("dft: {}", e))?;
    let fi = g.expect("frontend.mel_filterbank", &[bins as u64, c.n_mels as u64])?;
    let fb = gguf::to_f32(g, src, fi)?;
    let fbank = sink.weight_f32(&fb, c.n_mels, bins).map_err(|e| format!("frontend.mel_filterbank: {}", e))?;

    let cc = c.channels;
    let blk0 = tdnn(g, src, sink, "blk.0.conv", "blk.0", c.kernels[0], c.dilations[0], c.n_mels, cc)?;
    let w2 = cc / c.res2net_scale;
    let mut blocks = Vec::with_capacity(3);
    for b in 1..4 {
        let p = format!("blk.{}", b);
        let mut res2 = Vec::with_capacity(c.res2net_scale - 1);
        for j in 0..c.res2net_scale - 1 {
            let q = format!("{}.res2.{}", p, j);
            res2.push(tdnn(g, src, sink, &format!("{}.conv", q), &q, c.kernels[b], c.dilations[b], w2, w2)?);
        }
        blocks.push(SeRes2 {
            tdnn1: tdnn(g, src, sink, &format!("{}.tdnn1", p), &format!("{}.tdnn1", p), 1, 1, cc, cc)?,
            res2,
            tdnn2: tdnn(g, src, sink, &format!("{}.tdnn2", p), &format!("{}.tdnn2", p), 1, 1, cc, cc)?,
            se1: host_mat(g, src, &[&format!("{}.se.c1.weight", p)], c.se_channels, &[cc])?,
            se1_b: host(g, src, &format!("{}.se.c1.bias", p), c.se_channels)?,
            se2: host_mat(g, src, &[&format!("{}.se.c2.weight", p)], cc, &[c.se_channels])?,
            se2_b: host(g, src, &format!("{}.se.c2.bias", p), cc)?,
        });
    }
    let cm = c.mfa_channels;
    let mfa = Tdnn {
        w: mat_cols(g, src, sink, &["mfa.w1.weight", "mfa.w2.weight", "mfa.w3.weight"], cm, &[cc, cc, cc])?,
        bias: host(g, src, "mfa.bias", cm)?,
        scale: host(g, src, "mfa.bn.scale", cm)?,
        shift: host(g, src, "mfa.bn.shift", cm)?,
        k: 1,
        dilation: 1,
        c_in: 3 * cc,
        c_out: cm,
    };
    let a = c.attention_channels;
    Ok(Ecapa {
        dft,
        bins,
        fbank,
        blk0,
        blocks,
        mfa,
        asp_x: mat_cols(g, src, sink, &["asp.tdnn.x.weight"], a, &[cm])?,
        asp_ms: host_mat(g, src, &["asp.tdnn.mean.weight", "asp.tdnn.std.weight"], a, &[cm, cm])?,
        asp_b: host(g, src, "asp.tdnn.bias", a)?,
        asp_scale: host(g, src, "asp.tdnn.bn.scale", a)?,
        asp_shift: host(g, src, "asp.tdnn.bn.shift", a)?,
        attn: mat_cols(g, src, sink, &["asp.attn.weight"], cm, &[a])?,
        attn_b: host(g, src, "asp.attn.bias", cm)?,
        fc: host_mat(g, src, &["fc.weight"], c.embedding_dim, &[2 * cm])?,
        fc_b: host(g, src, "fc.bias", c.embedding_dim)?,
        cfg,
    })
}

/// Reusable host buffers for [`embed`] (grown as clips get longer).
#[derive(Default)]
pub struct Scratch {
    frames: Vec<f32>,
    spec: Vec<f32>,
    power: Vec<f32>,
    feats: Vec<f32>,
    cols: Vec<f32>,
    h: Vec<f32>,
    y: Vec<f32>,
    r: Vec<f32>,
    z: Vec<f32>,
    sub: Vec<f32>,
    cat: Vec<f32>,
    m: Vec<f32>,
    a: Vec<f32>,
    att: Vec<f32>,
}

fn grow(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

/// Reflect index into `[0, t)` (PyTorch's reflect padding: the edge is not repeated).
#[inline(always)]
fn reflect(i: isize, t: usize) -> usize {
    let t = t as isize;
    let mut i = i;
    if i < 0 {
        i = -i;
    }
    if i >= t {
        i = 2 * (t - 1) - i;
    }
    i as usize
}

/// Rows `[r0, r0 + rows)` of the `[T][k * c]` gather for a dilated conv
/// with reflect padding to the same length: block j of row t is input row
/// `t + j * d - pad`, reflected. Input row s is `x[s * stride..][..c]`, plus
/// `add[s * stride..][..c]` when given (a Res2Net chunk plus the previous
/// chunk's output).
#[allow(clippy::too_many_arguments)]
fn gather_rows(x: &[f32], add: Option<&[f32]>, stride: usize, t: usize, c: usize, k: usize, d: usize, r0: usize, out: &mut [f32]) {
    let pad = (d * (k - 1) / 2) as isize;
    let rows = out.len() / (k * c);
    for i in 0..rows {
        let r = r0 + i;
        for j in 0..k {
            let s = reflect(r as isize + (j * d) as isize - pad, t);
            let o = &mut out[(i * k + j) * c..(i * k + j + 1) * c];
            o.copy_from_slice(&x[s * stride..s * stride + c]);
            if let Some(a) = add {
                let a = &a[s * stride..s * stride + c];
                for q in 0..c {
                    o[q] += a[q];
                }
            }
        }
    }
}

#[cfg(test)]
fn gather(x: &[f32], stride: usize, t: usize, c: usize, k: usize, d: usize, out: &mut [f32]) {
    gather_rows(x, None, stride, t, c, k, d, 0, &mut out[..t * k * c]);
}

/// Row pieces for host work over `rows` rows of `work` values in all.
fn parts_for(par: &dyn crate::par::Parallel, rows: usize, work: usize) -> usize {
    par.threads().min(rows).min(work / 32768 + 1).max(1)
}

/// One TDNN block on `t` input rows of `c_in` values at `stride` (plus
/// `add` at the same stride, for k > 1 only): gathered first for k > 1.
#[allow(clippy::too_many_arguments)]
fn run_tdnn(ops: &mut CpuOps, name: &'static str, l: &Tdnn, x: &[f32], stride: usize, add: Option<&[f32]>, t: usize, cols: &mut Vec<f32>, out: &mut [f32]) {
    if l.k == 1 {
        assert!(stride == l.c_in && add.is_none(), "run_tdnn: a 1x1 layer takes contiguous rows");
        ops.matmul_host(name, x, &l.w, Some(&l.bias), out, t, Act::Relu, Some((&l.scale, &l.shift)));
    } else {
        let t0 = ops.clock();
        let unit = l.k * l.c_in;
        grow(cols, t * unit);
        let par = ops.par.clone();
        let parts = parts_for(par.as_ref(), t, t * unit);
        rows_mut(par.as_ref(), &mut cols[..t * unit], unit, t, parts, &|first, chunk| {
            gather_rows(x, add, stride, t, l.c_in, l.k, l.dilation, first, chunk);
        });
        ops.note("ecapa gather", t0);
        ops.matmul_host(name, cols, &l.w, Some(&l.bias), out, t, Act::Relu, Some((&l.scale, &l.shift)));
    }
}

/// The raw embedding of one clip of mono samples at the model's rate.
pub fn embed(model: &Ecapa, ops: &mut CpuOps, pcm: &[f32], s: &mut Scratch) -> Result<Vec<f32>, String> {
    let c = &model.cfg;
    if pcm.len() < c.min_samples().max(1) {
        return Err(format!("audio too short ({} samples; at least {})", pcm.len(), c.min_samples().max(1)));
    }
    let t = c.n_frames(pcm.len());
    let par = ops.par.clone();

    // Fbank. Frames of the zero-padded signal, one product for the STFT.
    let n = c.n_fft;
    let half = n / 2;
    let bins = model.bins;
    let t0 = ops.clock();
    grow(&mut s.frames, t * n);
    for r in 0..t {
        let row = &mut s.frames[r * n..(r + 1) * n];
        for (i, v) in row.iter_mut().enumerate() {
            let at = (r * c.hop + i) as isize - half as isize;
            *v = if at >= 0 && (at as usize) < pcm.len() { pcm[at as usize] } else { 0.0 };
        }
    }
    ops.note("ecapa host frames", t0);
    grow(&mut s.spec, t * 2 * bins);
    ops.matmul_host("ecapa stft", &s.frames, &model.dft, None, &mut s.spec, t, Act::None, None);
    let t0 = ops.clock();
    grow(&mut s.power, t * bins);
    for r in 0..t {
        let sp = &s.spec[r * 2 * bins..(r + 1) * 2 * bins];
        let pw = &mut s.power[r * bins..(r + 1) * bins];
        for j in 0..bins {
            pw[j] = sp[j] * sp[j] + sp[bins + j] * sp[bins + j];
        }
    }
    ops.note("ecapa host logmel", t0);
    let nm = c.n_mels;
    grow(&mut s.feats, t * nm);
    ops.matmul_host("ecapa fbank", &s.power, &model.fbank, None, &mut s.feats, t, Act::None, None);
    let t0 = ops.clock();
    let feats = &mut s.feats[..t * nm];
    let mut mx = f32::NEG_INFINITY;
    for v in feats.iter_mut() {
        *v = 10.0 * v.max(c.log_clamp).log10();
        mx = mx.max(*v);
    }
    let floor = mx - c.top_db;
    let mut mean = vec![0.0f64; nm];
    for r in 0..t {
        for j in 0..nm {
            let v = &mut feats[r * nm + j];
            if *v < floor {
                *v = floor;
            }
            mean[j] += *v as f64;
        }
    }
    for j in 0..nm {
        let m = (mean[j] / t as f64) as f32;
        for r in 0..t {
            feats[r * nm + j] -= m;
        }
    }

    ops.note("ecapa host logmel", t0);

    // Block 0.
    let cc = c.channels;
    grow(&mut s.h, t * cc);
    run_tdnn(ops, "ecapa blk0", &model.blk0, &s.feats, nm, None, t, &mut s.cols, &mut s.h);

    // SE-Res2Net blocks; each output also goes into its third of `cat`.
    let w2 = cc / c.res2net_scale;
    grow(&mut s.y, t * cc);
    grow(&mut s.r, t * cc);
    grow(&mut s.z, t * cc);
    grow(&mut s.sub, t * w2);
    grow(&mut s.cat, t * 3 * cc);
    for (bi, b) in model.blocks.iter().enumerate() {
        run_tdnn(ops, "ecapa tdnn1", &b.tdnn1, &s.h, cc, None, t, &mut s.cols, &mut s.y);
        let t0 = ops.clock();
        for r in 0..t {
            s.r[r * cc..r * cc + w2].copy_from_slice(&s.y[r * cc..r * cc + w2]);
        }
        ops.note("ecapa host res2", t0);
        for j in 1..c.res2net_scale {
            // Chunk j of y, plus the previous output from j = 2 on, gathered directly.
            let add = if j >= 2 { Some(&s.r[(j - 1) * w2..]) } else { None };
            run_tdnn(ops, "ecapa res2", &b.res2[j - 1], &s.y[j * w2..], cc, add, t, &mut s.cols, &mut s.sub);
            let t0 = ops.clock();
            for r in 0..t {
                s.r[r * cc + j * w2..r * cc + (j + 1) * w2].copy_from_slice(&s.sub[r * w2..(r + 1) * w2]);
            }
            ops.note("ecapa host res2", t0);
        }
        run_tdnn(ops, "ecapa tdnn2", &b.tdnn2, &s.r, cc, None, t, &mut s.cols, &mut s.z);
        // Squeeze-excitation.
        let t0 = ops.clock();
        let parts = parts_for(par.as_ref(), t, t * cc);
        let per = t.div_ceil(parts);
        let mut partial = vec![0.0f32; parts * cc];
        {
            let z = &s.z;
            rows_mut(par.as_ref(), &mut partial, cc, parts, parts, &|first, chunk| {
                for (i, acc) in chunk.chunks_mut(cc).enumerate() {
                    let p = first + i;
                    for r in p * per..((p + 1) * per).min(t) {
                        let zr = &z[r * cc..(r + 1) * cc];
                        for q in 0..cc {
                            acc[q] += zr[q];
                        }
                    }
                }
            });
        }
        let mut sq = vec![0.0f32; cc];
        for p in 0..parts {
            for q in 0..cc {
                sq[q] += partial[p * cc + q];
            }
        }
        let inv = 1.0 / t as f32;
        for v in sq.iter_mut() {
            *v *= inv;
        }
        ops.note("ecapa host se", t0);
        let mut s1 = vec![0.0f32; c.se_channels];
        matvec_host(ops, "ecapa se", &b.se1, &sq, &b.se1_b, Act::Relu, &mut s1);
        let mut s2 = vec![0.0f32; cc];
        matvec_host(ops, "ecapa se", &b.se2, &s1, &b.se2_b, Act::None, &mut s2);
        for v in s2.iter_mut() {
            *v = kernels::sigmoid(*v);
        }
        // h = z * s2 + h, also into cat[.., bi * cc..].
        let t0 = ops.clock();
        {
            let parts = parts_for(par.as_ref(), t, 2 * t * cc);
            let (hs, counts) = Slots::rows(&mut s.h[..t * cc], cc, t, parts);
            let (cs, _) = Slots::rows(&mut s.cat[..t * 3 * cc], 3 * cc, t, parts);
            let (z, s2r) = (&s.z, &s2);
            par.run(counts.len(), &|p| {
                let (Some(hp), Some(cp)) = (hs.take(p), cs.take(p)) else { return };
                let first = p * counts[0];
                for i in 0..counts[p] {
                    let hr = &mut hp[i * cc..(i + 1) * cc];
                    let zr = &z[(first + i) * cc..(first + i + 1) * cc];
                    for q in 0..cc {
                        hr[q] += zr[q] * s2r[q];
                    }
                    cp[i * 3 * cc + bi * cc..i * 3 * cc + (bi + 1) * cc].copy_from_slice(hr);
                }
            });
        }
        ops.note("ecapa host se", t0);
    }

    // MFA.
    let cm = c.mfa_channels;
    grow(&mut s.m, t * cm);
    run_tdnn(ops, "ecapa mfa", &model.mfa, &s.cat, 3 * cc, None, t, &mut s.cols, &mut s.m);

    // Attentive statistics pooling: global mean and std first.
    let t0 = ops.clock();
    let eps = c.asp_eps;
    let m = &s.m[..t * cm];
    let (mu, sd) = column_stats(par.as_ref(), m, t, cm, None, eps);
    let mut ms = Vec::with_capacity(2 * cm);
    ms.extend_from_slice(&mu);
    ms.extend_from_slice(&sd);
    ops.note("ecapa host pooling", t0);
    let ac = c.attention_channels;
    let mut cvec = vec![0.0f32; ac];
    matvec_host(ops, "ecapa asp", &model.asp_ms, &ms, &model.asp_b, Act::None, &mut cvec);
    grow(&mut s.a, t * ac);
    ops.matmul_host("ecapa asp", m, &model.asp_x, Some(&cvec), &mut s.a, t, Act::Relu, Some((&model.asp_scale, &model.asp_shift)));
    let t0 = ops.clock();
    for v in s.a[..t * ac].iter_mut() {
        *v = kernels::tanh(*v);
    }
    ops.note("ecapa host pooling", t0);
    grow(&mut s.att, t * cm);
    ops.matmul_host("ecapa asp", &s.a, &model.attn, Some(&model.attn_b), &mut s.att, t, Act::None, None);
    let t0 = ops.clock();
    let (mu2, sd2) = column_stats(par.as_ref(), &s.m[..t * cm], t, cm, Some(&s.att[..t * cm]), eps);
    let mut pooled = Vec::with_capacity(2 * cm);
    pooled.extend_from_slice(&mu2);
    pooled.extend_from_slice(&sd2);
    ops.note("ecapa host pooling", t0);
    let mut emb = vec![0.0f32; c.embedding_dim];
    matvec_host(ops, "ecapa fc", &model.fc, &pooled, &model.fc_b, Act::None, &mut emb);
    Ok(emb)
}

/// Per column of `x` `[t][c]`: the mean and `sqrt(max(var, eps))`, either
/// uniform over time or weighted by the softmax over time of `logits`
/// `[t][c]`. Columns are split across threads; sums in f32 along rows, so
/// the loops run across contiguous columns.
fn column_stats(par: &dyn crate::par::Parallel, x: &[f32], t: usize, c: usize, logits: Option<&[f32]>, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let jobs = par.threads().min(c / 64).max(1);
    let per = c.div_ceil(jobs);
    let mut sizes = Vec::with_capacity(jobs);
    for j in 0..jobs {
        sizes.push(2 * (((j + 1) * per).min(c) - (j * per).min(c)));
    }
    // Job j's piece: [mean | std] of its columns.
    let mut tmp = vec![0.0f32; 2 * c];
    {
        let slots = crate::par::Slots::new(&mut tmp[..], &sizes);
        par.run(jobs, &|j| {
            let Some(o) = slots.take(j) else { return };
            let lo = (j * per).min(c);
            let hi = ((j + 1) * per).min(c);
            let wdt = hi - lo;
            if wdt == 0 {
                return;
            }
            let (mean, sd) = o.split_at_mut(wdt);
            let mut var = vec![0.0f32; wdt];
            match logits {
                None => {
                    for r in 0..t {
                        let xr = &x[r * c + lo..r * c + hi];
                        for q in 0..wdt {
                            mean[q] += xr[q];
                        }
                    }
                    let inv = 1.0 / t as f32;
                    for q in 0..wdt {
                        mean[q] *= inv;
                    }
                    for r in 0..t {
                        let xr = &x[r * c + lo..r * c + hi];
                        for q in 0..wdt {
                            let d = xr[q] - mean[q];
                            var[q] += d * d;
                        }
                    }
                    for q in 0..wdt {
                        var[q] *= inv;
                    }
                }
                Some(lg) => {
                    let mut mx = vec![f32::NEG_INFINITY; wdt];
                    for r in 0..t {
                        let lr = &lg[r * c + lo..r * c + hi];
                        for q in 0..wdt {
                            mx[q] = mx[q].max(lr[q]);
                        }
                    }
                    // Softmax numerators, kept for the second pass.
                    let mut w = vec![0.0f32; t * wdt];
                    let mut sum = vec![0.0f32; wdt];
                    for r in 0..t {
                        let lr = &lg[r * c + lo..r * c + hi];
                        let xr = &x[r * c + lo..r * c + hi];
                        let wr = &mut w[r * wdt..(r + 1) * wdt];
                        for q in 0..wdt {
                            let e = kernels::exp(lr[q] - mx[q]);
                            wr[q] = e;
                            sum[q] += e;
                            mean[q] += e * xr[q];
                        }
                    }
                    for q in 0..wdt {
                        sum[q] = 1.0 / sum[q];
                        mean[q] *= sum[q];
                    }
                    for r in 0..t {
                        let xr = &x[r * c + lo..r * c + hi];
                        let wr = &w[r * wdt..(r + 1) * wdt];
                        for q in 0..wdt {
                            let d = xr[q] - mean[q];
                            var[q] += wr[q] * d * d;
                        }
                    }
                    for q in 0..wdt {
                        var[q] *= sum[q];
                    }
                }
            }
            for q in 0..wdt {
                sd[q] = var[q].max(eps).sqrt();
            }
        });
    }
    let mut mean = vec![0.0f32; c];
    let mut sd = vec![0.0f32; c];
    for j in 0..jobs {
        let lo = (j * per).min(c);
        let hi = ((j + 1) * per).min(c);
        let wdt = hi - lo;
        mean[lo..hi].copy_from_slice(&tmp[2 * lo..2 * lo + wdt]);
        sd[lo..hi].copy_from_slice(&tmp[2 * lo + wdt..2 * lo + 2 * wdt]);
    }
    (mean, sd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_matches_torch() {
        // torch.nn.functional.pad([0,1,2,3,4], (2, 2), mode='reflect') = [2,1,0,1,2,3,4,3,2]
        let got: Vec<usize> = (-2..7).map(|i| reflect(i, 5)).collect();
        assert_eq!(got, vec![2, 1, 0, 1, 2, 3, 4, 3, 2]);
    }

    /// `matmul_host` (narrow, so rows are split too; with the BatchNorm
    /// post-affine) against a plain loop, for F32 and F16 weights.
    #[test]
    fn matmul_host_narrow_with_post() {
        use crate::cpu::CpuLoader;
        use crate::par::{Parallel, Scoped};
        use crate::selftest::{to_f16_bytes, Rng};
        use std::sync::Arc;
        let (m, k, n) = (53, 384, 128);
        let mut rng = Rng::new(7);
        let x = rng.fill(m * k, 1.0);
        let w = rng.fill(n * k, 0.1);
        let bias = rng.fill(n, 0.5);
        let scale = rng.fill(n, 2.0);
        let shift = rng.fill(n, 1.0);
        let w16: Vec<f32> = w.iter().map(|&v| kernels::f16_to_f32(kernels::f32_to_f16(v))).collect();
        let par: Arc<dyn Parallel> = Arc::new(Scoped(4));
        let mut l = CpuLoader::new(par.clone());
        let wf = l.weight_f32(&w, n, k).unwrap();
        let wh = l.weight_f16(&[&to_f16_bytes(&w)], n, k).unwrap();
        let mut ops = CpuOps::new(l.finish(), &kernels::PORTABLE, par);
        for (wt, wv) in [(wf, &w), (wh, &w16)] {
            let mut out = vec![0.0f32; m * n];
            ops.matmul_host("test", &x, &wt, Some(&bias), &mut out, m, Act::Relu, Some((&scale, &shift)));
            for r in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        acc += x[r * k + c] as f64 * wv[j * k + c] as f64;
                    }
                    let want = ((acc as f32 + bias[j]).max(0.0)) * scale[j] + shift[j];
                    let got = out[r * n + j];
                    assert!((got - want).abs() <= 1e-4 * (1.0 + want.abs()), "row {} col {}: {} vs {}", r, j, got, want);
                }
            }
        }
    }

    #[test]
    fn gather_dilated() {
        // t = 4, c = 1, k = 3, d = 2: pad 2.
        let x = [10.0, 11.0, 12.0, 13.0];
        let mut out = vec![0.0; 12];
        gather(&x, 1, 4, 1, 3, 2, &mut out);
        assert_eq!(out, vec![12.0, 10.0, 12.0, 11.0, 11.0, 13.0, 10.0, 12.0, 12.0, 11.0, 13.0, 11.0]);
    }
}
