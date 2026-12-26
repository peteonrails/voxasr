//! Native GTCRN (Group Temporal Convolutional Recurrent Network) 16 kHz
//! speech enhancer, loaded from GGUF (`general.architecture = "gtcrn"`).
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, zero external dependencies (includes
//! an in-house 512-point radix-2 FFT/IFFT for sqrt-Hann STFT/ISTFT).

use crate::gguf::{self, Gguf, TensorSource};
use std::f32::consts::PI;

pub const N_FFT: usize = 512;
pub const HOP_LENGTH: usize = 256;
pub const FREQ_BINS: usize = N_FFT / 2 + 1; // 257
pub const ERB_SUBBAND_1: usize = 65;
pub const ERB_SUBBAND_2: usize = 64;
pub const ERB_BINS: usize = ERB_SUBBAND_1 + ERB_SUBBAND_2; // 129

struct GruUni {
    in_dim: usize,
    hidden: usize,
    /// `[3 * hidden][in_dim]` (ONNX z, r, h gate order)
    w: Vec<f32>,
    /// `[3 * hidden][hidden]`
    r: Vec<f32>,
    /// `[6 * hidden]`: `[wb_z, wb_r, wb_h, rb_z, rb_r, rb_h]`
    b: Vec<f32>,
}

struct GruBi {
    fwd: GruUni,
    bwd: GruUni,
}

struct GtBlock {
    dilation: usize,
    /// `[16][24]`
    pw1_w: Vec<f32>,
    pw1_b: Vec<f32>,
    prelu1: f32,
    /// `[16][3][3]` (causal along time tap 0..3, freq tap 0..3)
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    prelu2: f32,
    /// `[8][16]`
    pw2_w: Vec<f32>,
    pw2_b: Vec<f32>,
    tra_gru: GruUni,
    /// `[16][8]` (input 16 -> output 8, matmul `h @ W + b`)
    tra_fc_w: Vec<f32>,
    tra_fc_b: Vec<f32>,
}

struct Dpgrnn {
    intra_g0: GruBi,
    intra_g1: GruBi,
    /// `[16][16]` (`x @ W + b`)
    intra_fc_w: Vec<f32>,
    intra_fc_b: Vec<f32>,
    /// `[33][16]`
    intra_ln_w: Vec<f32>,
    intra_ln_b: Vec<f32>,
    inter_g0: GruUni,
    inter_g1: GruUni,
    /// `[16][16]`
    inter_fc_w: Vec<f32>,
    inter_fc_b: Vec<f32>,
    /// `[33][16]`
    inter_ln_w: Vec<f32>,
    inter_ln_b: Vec<f32>,
}

/// Immutable GTCRN model weights loaded from GGUF.
pub struct Gtcrn {
    /// `[192][64]`
    erb_bm: Vec<f32>,
    /// `[64][192]`
    erb_bs: Vec<f32>,
    /// `[16][9][5]`
    enc0_w: Vec<f32>,
    enc0_b: Vec<f32>,
    enc0_prelu: f32,
    /// `[16][8][5]` (groups=2)
    enc1_w: Vec<f32>,
    enc1_b: Vec<f32>,
    enc1_prelu: f32,
    enc_gt: [GtBlock; 3],
    dp: [Dpgrnn; 2],
    dec_gt: [GtBlock; 3],
    /// `[16][8][5]` (ConvTranspose2d, groups=2)
    dec3_w: Vec<f32>,
    dec3_b: Vec<f32>,
    dec3_prelu: f32,
    /// `[16][2][5]` (ConvTranspose2d, groups=1)
    dec4_w: Vec<f32>,
    dec4_b: Vec<f32>,
}

/// Streaming frame-by-frame state for GTCRN.
pub struct GtcrnState {
    /// Causal conv history for each of the 3 enc and 3 dec GTConvBlocks.
    /// Layout: `[block][16][2*dilation][33]` (stored as `[2*dilation][16][33]`).
    enc_conv: [Vec<f32>; 3],
    dec_conv: [Vec<f32>; 3],
    enc_tra: [[f32; 16]; 3],
    dec_tra: [[f32; 16]; 3],
    /// Inter-RNN hidden state per DPGRNN: `[2][33][16]`.
    inter_h: [[[f32; 16]; 33]; 2],
}

impl Default for GtcrnState {
    fn default() -> Self {
        Self::new()
    }
}

impl GtcrnState {
    pub fn new() -> Self {
        let enc_dils = [1usize, 2, 5];
        let dec_dils = [5usize, 2, 1];
        Self {
            enc_conv: [
                vec![0.0; 2 * enc_dils[0] * 16 * 33],
                vec![0.0; 2 * enc_dils[1] * 16 * 33],
                vec![0.0; 2 * enc_dils[2] * 16 * 33],
            ],
            dec_conv: [
                vec![0.0; 2 * dec_dils[0] * 16 * 33],
                vec![0.0; 2 * dec_dils[1] * 16 * 33],
                vec![0.0; 2 * dec_dils[2] * 16 * 33],
            ],
            enc_tra: [[0.0; 16]; 3],
            dec_tra: [[0.0; 16]; 3],
            inter_h: [[[0.0; 16]; 33]; 2],
        }
    }
}

fn load_f32(g: &Gguf, src: &dyn TensorSource, name: &str) -> Result<Vec<f32>, String> {
    let idx = g.find(name)?;
    gguf::to_f32(g, src, idx)
}

fn load_scalar(g: &Gguf, src: &dyn TensorSource, name: &str) -> Result<f32, String> {
    let v = load_f32(g, src, name)?;
    v.first()
        .copied()
        .ok_or_else(|| format!("gtcrn: empty scalar {name}"))
}

fn load_gru_uni(
    g: &Gguf,
    src: &dyn TensorSource,
    prefix: &str,
    in_dim: usize,
    hidden: usize,
) -> Result<GruUni, String> {
    Ok(GruUni {
        in_dim,
        hidden,
        w: load_f32(g, src, &format!("{prefix}.w"))?,
        r: load_f32(g, src, &format!("{prefix}.r"))?,
        b: load_f32(g, src, &format!("{prefix}.b"))?,
    })
}

fn load_gru_bi(
    g: &Gguf,
    src: &dyn TensorSource,
    prefix: &str,
    in_dim: usize,
    hidden: usize,
) -> Result<GruBi, String> {
    let w = load_f32(g, src, &format!("{prefix}.w"))?;
    let r = load_f32(g, src, &format!("{prefix}.r"))?;
    let b = load_f32(g, src, &format!("{prefix}.b"))?;
    let wn = 3 * hidden * in_dim;
    let rn = 3 * hidden * hidden;
    let bn = 6 * hidden;
    if w.len() != 2 * wn || r.len() != 2 * rn || b.len() != 2 * bn {
        return Err(format!("gtcrn: bad bidirectional GRU shape for {prefix}"));
    }
    Ok(GruBi {
        fwd: GruUni {
            in_dim,
            hidden,
            w: w[..wn].to_vec(),
            r: r[..rn].to_vec(),
            b: b[..bn].to_vec(),
        },
        bwd: GruUni {
            in_dim,
            hidden,
            w: w[wn..].to_vec(),
            r: r[rn..].to_vec(),
            b: b[bn..].to_vec(),
        },
    })
}

fn load_gt_block(
    g: &Gguf,
    src: &dyn TensorSource,
    prefix: &str,
    dilation: usize,
) -> Result<GtBlock, String> {
    Ok(GtBlock {
        dilation,
        pw1_w: load_f32(g, src, &format!("{prefix}.pw1.w"))?,
        pw1_b: load_f32(g, src, &format!("{prefix}.pw1.b"))?,
        prelu1: load_scalar(g, src, &format!("{prefix}.prelu1"))?,
        dw_w: load_f32(g, src, &format!("{prefix}.dw.w"))?,
        dw_b: load_f32(g, src, &format!("{prefix}.dw.b"))?,
        prelu2: load_scalar(g, src, &format!("{prefix}.prelu2"))?,
        pw2_w: load_f32(g, src, &format!("{prefix}.pw2.w"))?,
        pw2_b: load_f32(g, src, &format!("{prefix}.pw2.b"))?,
        tra_gru: load_gru_uni(g, src, &format!("{prefix}.tra"), 8, 16)?,
        tra_fc_w: load_f32(g, src, &format!("{prefix}.tra.fc.w"))?,
        tra_fc_b: load_f32(g, src, &format!("{prefix}.tra.fc.b"))?,
    })
}

fn load_dpgrnn(g: &Gguf, src: &dyn TensorSource, prefix: &str) -> Result<Dpgrnn, String> {
    Ok(Dpgrnn {
        intra_g0: load_gru_bi(g, src, &format!("{prefix}.intra.g0"), 8, 4)?,
        intra_g1: load_gru_bi(g, src, &format!("{prefix}.intra.g1"), 8, 4)?,
        intra_fc_w: load_f32(g, src, &format!("{prefix}.intra.fc.w"))?,
        intra_fc_b: load_f32(g, src, &format!("{prefix}.intra.fc.b"))?,
        intra_ln_w: load_f32(g, src, &format!("{prefix}.intra.ln.w"))?,
        intra_ln_b: load_f32(g, src, &format!("{prefix}.intra.ln.b"))?,
        inter_g0: load_gru_uni(g, src, &format!("{prefix}.inter.g0"), 8, 8)?,
        inter_g1: load_gru_uni(g, src, &format!("{prefix}.inter.g1"), 8, 8)?,
        inter_fc_w: load_f32(g, src, &format!("{prefix}.inter.fc.w"))?,
        inter_fc_b: load_f32(g, src, &format!("{prefix}.inter.fc.b"))?,
        inter_ln_w: load_f32(g, src, &format!("{prefix}.inter.ln.w"))?,
        inter_ln_b: load_f32(g, src, &format!("{prefix}.inter.ln.b"))?,
    })
}

struct BytesSource<'a>(&'a [u8]);

impl TensorSource for BytesSource<'_> {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), String> {
        let start = offset as usize;
        let end = start.checked_add(dst.len()).ok_or("gtcrn: offset overflow")?;
        if end > self.0.len() {
            return Err(String::from("gtcrn: read past end of buffer"));
        }
        dst.copy_from_slice(&self.0[start..end]);
        Ok(())
    }
    fn bytes(&self, offset: u64, len: usize) -> Option<&[u8]> {
        let start = offset as usize;
        let end = start.checked_add(len)?;
        self.0.get(start..end)
    }
}

impl Gtcrn {
    /// Parse a GTCRN GGUF directly from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let src = BytesSource(bytes);
        let g = gguf::read_header(&src)?;
        Self::load(&g, &src)
    }

    /// Load GTCRN weights from a parsed GGUF file.
    pub fn load(g: &Gguf, src: &dyn TensorSource) -> Result<Self, String> {
        if g.get_str("general.architecture")? != "gtcrn" {
            return Err(String::from("not a gtcrn model"));
        }
        Ok(Self {
            erb_bm: load_f32(g, src, "erb.bm")?,
            erb_bs: load_f32(g, src, "erb.bs")?,
            enc0_w: load_f32(g, src, "enc.0.w")?,
            enc0_b: load_f32(g, src, "enc.0.b")?,
            enc0_prelu: load_scalar(g, src, "enc.0.prelu")?,
            enc1_w: load_f32(g, src, "enc.1.w")?,
            enc1_b: load_f32(g, src, "enc.1.b")?,
            enc1_prelu: load_scalar(g, src, "enc.1.prelu")?,
            enc_gt: [
                load_gt_block(g, src, "enc.gt.0", 1)?,
                load_gt_block(g, src, "enc.gt.1", 2)?,
                load_gt_block(g, src, "enc.gt.2", 5)?,
            ],
            dp: [load_dpgrnn(g, src, "dp.0")?, load_dpgrnn(g, src, "dp.1")?],
            dec_gt: [
                load_gt_block(g, src, "dec.gt.0", 5)?,
                load_gt_block(g, src, "dec.gt.1", 2)?,
                load_gt_block(g, src, "dec.gt.2", 1)?,
            ],
            dec3_w: load_f32(g, src, "dec.3.w")?,
            dec3_b: load_f32(g, src, "dec.3.b")?,
            dec3_prelu: load_scalar(g, src, "dec.3.prelu")?,
            dec4_w: load_f32(g, src, "dec.4.w")?,
            dec4_b: load_f32(g, src, "dec.4.b")?,
        })
    }

    /// Enhance a single STFT frame `[257][2]` (interleaved `re, im`), updating
    /// `state` and returning the enhanced `[257][2]` frame.
    pub fn enhance_frame(
        &self,
        state: &mut GtcrnState,
        mix: &[f32; FREQ_BINS * 2],
    ) -> [f32; FREQ_BINS * 2] {
        // 1. Build 3-channel input [mag, re, im] -> [3][257]
        let mut feat257 = [0.0f32; 3 * FREQ_BINS];
        for f in 0..FREQ_BINS {
            let re = mix[f * 2];
            let im = mix[f * 2 + 1];
            feat257[f] = (re * re + im * im + 1e-12).sqrt();
            feat257[FREQ_BINS + f] = re;
            feat257[2 * FREQ_BINS + f] = im;
        }

        // 2. ERB compression: [3][257] -> [3][129]
        let mut feat129 = [0.0f32; 3 * ERB_BINS];
        for c in 0..3 {
            let src = &feat257[c * FREQ_BINS..(c + 1) * FREQ_BINS];
            let dst = &mut feat129[c * ERB_BINS..(c + 1) * ERB_BINS];
            dst[..ERB_SUBBAND_1].copy_from_slice(&src[..ERB_SUBBAND_1]);
            for b in 0..ERB_SUBBAND_2 {
                let mut acc = 0.0f32;
                for k in 0..192 {
                    acc += src[ERB_SUBBAND_1 + k] * self.erb_bm[k * ERB_SUBBAND_2 + b];
                }
                dst[ERB_SUBBAND_1 + b] = acc;
            }
        }

        // 3. SFE (kernel=3, pad=1 along freq): [3][129] -> [9][129]
        let mut sfe_in = [0.0f32; 9 * ERB_BINS];
        sfe_k3(&feat129, 3, ERB_BINS, &mut sfe_in);

        // 4. Encoder
        // enc.0: Conv1d(9->16, k=5, s=2, pad=2) + PReLU -> [16][65]
        let mut e0 = [0.0f32; 16 * 65];
        conv_k5_s2(&sfe_in, 9, 129, &self.enc0_w, &self.enc0_b, 16, 1, 65, &mut e0);
        prelu_inplace(&mut e0, self.enc0_prelu);

        // enc.1: Conv1d(16->16, k=5, s=2, pad=2, groups=2) + PReLU -> [16][33]
        let mut e1 = [0.0f32; 16 * 33];
        conv_k5_s2(&e0, 16, 65, &self.enc1_w, &self.enc1_b, 16, 2, 33, &mut e1);
        prelu_inplace(&mut e1, self.enc1_prelu);

        // enc.gt.0..2: 3 GTConvBlocks -> [16][33]
        let mut e2 = [0.0f32; 16 * 33];
        run_gt_block(&self.enc_gt[0], &e1, &mut state.enc_conv[0], &mut state.enc_tra[0], &mut e2);
        let mut e3 = [0.0f32; 16 * 33];
        run_gt_block(&self.enc_gt[1], &e2, &mut state.enc_conv[1], &mut state.enc_tra[1], &mut e3);
        let mut e4 = [0.0f32; 16 * 33];
        run_gt_block(&self.enc_gt[2], &e3, &mut state.enc_conv[2], &mut state.enc_tra[2], &mut e4);

        // 5. 2x DPGRNN over [16][33]
        let mut x = e4;
        run_dpgrnn(&self.dp[0], &mut x, &mut state.inter_h[0]);
        run_dpgrnn(&self.dp[1], &mut x, &mut state.inter_h[1]);

        // 6. Decoder with additive skip connections
        let mut d0 = [0.0f32; 16 * 33];
        add_slice(&mut x, &e4);
        run_gt_block(&self.dec_gt[0], &x, &mut state.dec_conv[0], &mut state.dec_tra[0], &mut d0);

        let mut d1 = [0.0f32; 16 * 33];
        add_slice(&mut d0, &e3);
        run_gt_block(&self.dec_gt[1], &d0, &mut state.dec_conv[1], &mut state.dec_tra[1], &mut d1);

        let mut d2 = [0.0f32; 16 * 33];
        add_slice(&mut d1, &e2);
        run_gt_block(&self.dec_gt[2], &d1, &mut state.dec_conv[2], &mut state.dec_tra[2], &mut d2);

        // dec.3: ConvTranspose1d(16->16, k=5, s=2, pad=2, groups=2) + PReLU -> [16][65]
        add_slice(&mut d2, &e1);
        let mut d3 = [0.0f32; 16 * 65];
        deconv_k5_s2(&d2, 16, 33, &self.dec3_w, &self.dec3_b, 16, 2, 65, &mut d3);
        prelu_inplace(&mut d3, self.dec3_prelu);

        // dec.4: ConvTranspose1d(16->2, k=5, s=2, pad=2, groups=1) + Tanh -> [2][129]
        add_slice(&mut d3, &e0);
        let mut mask129 = [0.0f32; 2 * ERB_BINS];
        deconv_k5_s2(&d3, 16, 65, &self.dec4_w, &self.dec4_b, 2, 1, ERB_BINS, &mut mask129);
        for v in &mut mask129 {
            *v = v.tanh();
        }

        // 7. ERB expansion: [2][129] -> [2][257] + complex ratio mask
        let mut out = [0.0f32; FREQ_BINS * 2];
        for f in 0..ERB_SUBBAND_1 {
            let mr = mask129[f];
            let mi = mask129[ERB_BINS + f];
            let xr = mix[f * 2];
            let xi = mix[f * 2 + 1];
            out[f * 2] = mr * xr - mi * xi;
            out[f * 2 + 1] = mr * xi + mi * xr;
        }
        for k in 0..192 {
            let mut mr = 0.0f32;
            let mut mi = 0.0f32;
            for b in 0..ERB_SUBBAND_2 {
                let w = self.erb_bs[b * 192 + k];
                mr += mask129[ERB_SUBBAND_1 + b] * w;
                mi += mask129[ERB_BINS + ERB_SUBBAND_1 + b] * w;
            }
            let f = ERB_SUBBAND_1 + k;
            let xr = mix[f * 2];
            let xi = mix[f * 2 + 1];
            out[f * 2] = mr * xr - mi * xi;
            out[f * 2 + 1] = mr * xi + mi * xr;
        }
        out
    }

    /// Enhance 16 kHz mono PCM samples end-to-end (STFT -> GTCRN -> ISTFT).
    pub fn enhance(&self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() {
            return Vec::new();
        }
        let frames = stft(samples);
        if frames.is_empty() {
            return samples.to_vec();
        }
        let mut state = GtcrnState::new();
        let mut enh = Vec::with_capacity(frames.len());
        for frame in &frames {
            enh.push(self.enhance_frame(&mut state, frame));
        }
        istft(&enh, samples.len())
    }
}

fn add_slice(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

fn prelu_inplace(x: &mut [f32], alpha: f32) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= alpha;
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Subband Feature Extraction: unfold kernel=3, pad=1 along freq.
fn sfe_k3(input: &[f32], channels: usize, freq: usize, out: &mut [f32]) {
    for c in 0..channels {
        let src = &input[c * freq..(c + 1) * freq];
        for k in 0..3 {
            let dst = &mut out[(c * 3 + k) * freq..(c * 3 + k + 1) * freq];
            for f in 0..freq {
                dst[f] = if f + k >= 1 && f + k - 1 < freq {
                    src[f + k - 1]
                } else {
                    0.0
                };
            }
        }
    }
}

fn conv_k5_s2(
    input: &[f32],
    c_in: usize,
    f_in: usize,
    weight: &[f32],
    bias: &[f32],
    c_out: usize,
    groups: usize,
    f_out: usize,
    out: &mut [f32],
) {
    let in_per_g = c_in / groups;
    let out_per_g = c_out / groups;
    for g in 0..groups {
        for oc_local in 0..out_per_g {
            let oc = g * out_per_g + oc_local;
            let b = bias[oc];
            let w_oc = &weight[oc * in_per_g * 5..(oc + 1) * in_per_g * 5];
            for fo in 0..f_out {
                let mut acc = b;
                let center = fo * 2;
                for ic_local in 0..in_per_g {
                    let ic = g * in_per_g + ic_local;
                    let in_row = &input[ic * f_in..(ic + 1) * f_in];
                    let w_row = &w_oc[ic_local * 5..(ic_local + 1) * 5];
                    for k in 0..5 {
                        if center + k >= 2 && center + k - 2 < f_in {
                            acc += w_row[k] * in_row[center + k - 2];
                        }
                    }
                }
                out[oc * f_out + fo] = acc;
            }
        }
    }
}

fn deconv_k5_s2(
    input: &[f32],
    c_in: usize,
    f_in: usize,
    weight: &[f32],
    bias: &[f32],
    c_out: usize,
    groups: usize,
    f_out: usize,
    out: &mut [f32],
) {
    let in_per_g = c_in / groups;
    let out_per_g = c_out / groups;
    for oc in 0..c_out {
        let b = bias[oc];
        for fo in 0..f_out {
            out[oc * f_out + fo] = b;
        }
    }
    for g in 0..groups {
        for ic_local in 0..in_per_g {
            let ic = g * in_per_g + ic_local;
            let in_row = &input[ic * f_in..(ic + 1) * f_in];
            let w_ic = &weight[ic * out_per_g * 5..(ic + 1) * out_per_g * 5];
            for fi in 0..f_in {
                let x = in_row[fi];
                let base = fi * 2;
                for oc_local in 0..out_per_g {
                    let oc = g * out_per_g + oc_local;
                    let w_row = &w_ic[oc_local * 5..(oc_local + 1) * 5];
                    for k in 0..5 {
                        if base + k >= 2 && base + k - 2 < f_out {
                            out[oc * f_out + (base + k - 2)] += x * w_row[k];
                        }
                    }
                }
            }
        }
    }
}

/// ONNX GRU single step (`linear_before_reset = 1`, gate order z, r, h).
fn gru_step(gru: &GruUni, x: &[f32], h: &mut [f32]) {
    let hid = gru.hidden;
    let ind = gru.in_dim;
    let mut new_h = [0.0f32; 16];
    let wb = &gru.b[..3 * hid];
    let rb = &gru.b[3 * hid..6 * hid];

    // z gate (0..hid), r gate (hid..2*hid), h gate (2*hid..3*hid)
    let mut z = [0.0f32; 16];
    let mut r = [0.0f32; 16];
    for i in 0..hid {
        let mut az = wb[i] + rb[i];
        let mut ar = wb[hid + i] + rb[hid + i];
        let wz = &gru.w[i * ind..(i + 1) * ind];
        let wr = &gru.w[(hid + i) * ind..(hid + i + 1) * ind];
        let rz = &gru.r[i * hid..(i + 1) * hid];
        let rr = &gru.r[(hid + i) * hid..(hid + i + 1) * hid];
        for j in 0..ind {
            az += wz[j] * x[j];
            ar += wr[j] * x[j];
        }
        for j in 0..hid {
            az += rz[j] * h[j];
            ar += rr[j] * h[j];
        }
        z[i] = sigmoid(az);
        r[i] = sigmoid(ar);
    }
    for i in 0..hid {
        let mut wx = wb[2 * hid + i];
        let mut rh = rb[2 * hid + i];
        let wh = &gru.w[(2 * hid + i) * ind..(2 * hid + i + 1) * ind];
        let r_h = &gru.r[(2 * hid + i) * hid..(2 * hid + i + 1) * hid];
        for j in 0..ind {
            wx += wh[j] * x[j];
        }
        for j in 0..hid {
            rh += r_h[j] * h[j];
        }
        let n = (wx + r[i] * rh).tanh();
        new_h[i] = (1.0 - z[i]) * n + z[i] * h[i];
    }
    h[..hid].copy_from_slice(&new_h[..hid]);
}

fn run_gt_block(
    blk: &GtBlock,
    input: &[f32; 16 * 33],
    conv_cache: &mut [f32],
    tra_h: &mut [f32; 16],
    out: &mut [f32; 16 * 33],
) {
    // Split into x1 = input[0..8], x2 = input[8..16].
    let x1 = &input[..8 * 33];
    let x2 = &input[8 * 33..];

    // SFE on x1: [8][33] -> [24][33]
    let mut sfe = [0.0f32; 24 * 33];
    sfe_k3(x1, 8, 33, &mut sfe);

    // pw1: [24][33] -> [16][33] + PReLU
    let mut h1 = [0.0f32; 16 * 33];
    for oc in 0..16 {
        let b = blk.pw1_b[oc];
        let w_row = &blk.pw1_w[oc * 24..(oc + 1) * 24];
        for f in 0..33 {
            let mut acc = b;
            for ic in 0..24 {
                acc += w_row[ic] * sfe[ic * 33 + f];
            }
            h1[oc * 33 + f] = if acc < 0.0 { acc * blk.prelu1 } else { acc };
        }
    }

    // Causal dilated depthwise conv (kH=3, kW=3, dilation=(d, 1), pad_w=1)
    // conv_cache holds the last `2 * d` frames as `[slot][16][33]` where slot 0 is oldest.
    let d = blk.dilation;
    let cache_len = 2 * d;
    let frame_sz = 16 * 33;
    let mut h2 = [0.0f32; 16 * 33];
    for c in 0..16 {
        let b = blk.dw_b[c];
        let w_c = &blk.dw_w[c * 9..(c + 1) * 9];
        // Tap 0 = t - 2*d (cache slot 0), Tap 1 = t - d (cache slot d), Tap 2 = t (h1)
        let src0 = &conv_cache[c * 33..(c + 1) * 33];
        let src1 = &conv_cache[d * frame_sz + c * 33..d * frame_sz + (c + 1) * 33];
        let src2 = &h1[c * 33..(c + 1) * 33];
        let srcs = [src0, src1, src2];
        for f in 0..33 {
            let mut acc = b;
            for kt in 0..3 {
                let s = srcs[kt];
                for kf in 0..3 {
                    if f + kf >= 1 && f + kf - 1 < 33 {
                        acc += w_c[kt * 3 + kf] * s[f + kf - 1];
                    }
                }
            }
            h2[c * 33 + f] = if acc < 0.0 { acc * blk.prelu2 } else { acc };
        }
    }
    // Shift conv_cache left by 1 frame and append h1.
    conv_cache.copy_within(frame_sz..cache_len * frame_sz, 0);
    conv_cache[(cache_len - 1) * frame_sz..cache_len * frame_sz].copy_from_slice(&h1);

    // pw2: [16][33] -> [8][33]
    let mut h3 = [0.0f32; 8 * 33];
    for oc in 0..8 {
        let b = blk.pw2_b[oc];
        let w_row = &blk.pw2_w[oc * 16..(oc + 1) * 16];
        for f in 0..33 {
            let mut acc = b;
            for ic in 0..16 {
                acc += w_row[ic] * h2[ic * 33 + f];
            }
            h3[oc * 33 + f] = acc;
        }
    }

    // TRA: mean(h3^2, dim=freq) -> GRU(8->16) -> FC(16->8) -> Sigmoid -> h3 * att
    let mut energy = [0.0f32; 8];
    for c in 0..8 {
        let mut s = 0.0f32;
        for f in 0..33 {
            let v = h3[c * 33 + f];
            s += v * v;
        }
        energy[c] = s / 33.0;
    }
    gru_step(&blk.tra_gru, &energy, tra_h);
    let mut att = [0.0f32; 8];
    for o in 0..8 {
        let mut acc = blk.tra_fc_b[o];
        for i in 0..16 {
            acc += tra_h[i] * blk.tra_fc_w[i * 8 + o];
        }
        att[o] = sigmoid(acc);
    }
    for c in 0..8 {
        let g = att[c];
        for f in 0..33 {
            h3[c * 33 + f] *= g;
        }
    }

    // Channel shuffle: interleave h3 (8 ch) and x2 (8 ch) -> out (16 ch).
    for c in 0..8 {
        out[(2 * c) * 33..(2 * c + 1) * 33].copy_from_slice(&h3[c * 33..(c + 1) * 33]);
        out[(2 * c + 1) * 33..(2 * c + 2) * 33].copy_from_slice(&x2[c * 33..(c + 1) * 33]);
    }
}

fn run_dpgrnn(dp: &Dpgrnn, x_cf: &mut [f32; 16 * 33], inter_h: &mut [[f32; 16]; 33]) {
    // Transpose [16][33] -> [33][16]
    let mut x = [[0.0f32; 16]; 33];
    for c in 0..16 {
        for f in 0..33 {
            x[f][c] = x_cf[c * 33 + f];
        }
    }

    // Intra-RNN: bidirectional grouped GRU over freq 0..33
    let mut intra_out = [[0.0f32; 16]; 33];
    for (grp, bi) in [(&dp.intra_g0, 0usize), (&dp.intra_g1, 8usize)] {
        let mut hf = [0.0f32; 4];
        let mut hb = [0.0f32; 4];
        for f in 0..33 {
            gru_step(&grp.fwd, &x[f][bi..bi + 8], &mut hf);
            intra_out[f][bi..bi + 4].copy_from_slice(&hf);
        }
        for f in (0..33).rev() {
            gru_step(&grp.bwd, &x[f][bi..bi + 8], &mut hb);
            intra_out[f][bi + 4..bi + 8].copy_from_slice(&hb);
        }
    }
    // Linear [16->16] + LayerNorm([33, 16]) + residual
    let mut proj = [[0.0f32; 16]; 33];
    for f in 0..33 {
        for o in 0..16 {
            let mut acc = dp.intra_fc_b[o];
            for i in 0..16 {
                acc += intra_out[f][i] * dp.intra_fc_w[i * 16 + o];
            }
            proj[f][o] = acc;
        }
    }
    layer_norm_33x16(&mut proj, &dp.intra_ln_w, &dp.intra_ln_b);
    for f in 0..33 {
        for c in 0..16 {
            x[f][c] += proj[f][c];
        }
    }

    // Inter-RNN: unidirectional grouped GRU over time per freq bin
    let mut inter_out = [[0.0f32; 16]; 33];
    for f in 0..33 {
        gru_step(&dp.inter_g0, &x[f][0..8], &mut inter_h[f][0..8]);
        gru_step(&dp.inter_g1, &x[f][8..16], &mut inter_h[f][8..16]);
        inter_out[f] = inter_h[f];
    }
    for f in 0..33 {
        for o in 0..16 {
            let mut acc = dp.inter_fc_b[o];
            for i in 0..16 {
                acc += inter_out[f][i] * dp.inter_fc_w[i * 16 + o];
            }
            proj[f][o] = acc;
        }
    }
    layer_norm_33x16(&mut proj, &dp.inter_ln_w, &dp.inter_ln_b);
    for f in 0..33 {
        for c in 0..16 {
            x[f][c] += proj[f][c];
        }
    }

    // Transpose back [33][16] -> [16][33]
    for c in 0..16 {
        for f in 0..33 {
            x_cf[c * 33 + f] = x[f][c];
        }
    }
}

fn layer_norm_33x16(x: &mut [[f32; 16]; 33], w: &[f32], b: &[f32]) {
    let n = (33 * 16) as f32;
    let mut mean = 0.0f32;
    for row in x.iter() {
        for &v in row {
            mean += v;
        }
    }
    mean /= n;
    let mut var = 0.0f32;
    for row in x.iter() {
        for &v in row {
            let d = v - mean;
            var += d * d;
        }
    }
    let inv = 1.0 / (var / n + 1e-8).sqrt();
    for f in 0..33 {
        for c in 0..16 {
            let idx = f * 16 + c;
            x[f][c] = (x[f][c] - mean) * inv * w[idx] + b[idx];
        }
    }
}

// ---------------------------------------------------------------------------
// Built-in 512-point radix-2 FFT / IFFT and sqrt-Hann STFT / ISTFT

fn sqrt_hann_window() -> [f32; N_FFT] {
    let mut win = [0.0f32; N_FFT];
    for (i, v) in win.iter_mut().enumerate() {
        let hann = 0.5 * (1.0 - (2.0 * PI * i as f32 / N_FFT as f32).cos());
        *v = hann.sqrt();
    }
    win
}

/// In-place 512-point Cooley-Tukey radix-2 FFT (`inverse = false`) or IFFT (`inverse = true`).
fn fft512(re: &mut [f32; N_FFT], im: &mut [f32; N_FFT], inverse: bool) {
    // Bit-reversal permutation (log2(512) = 9 bits).
    for i in 0..N_FFT {
        let j = (i as u16).reverse_bits() as usize >> 7;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut len = 2;
    while len <= N_FFT {
        let half = len / 2;
        let angle = sign * 2.0 * PI / len as f32;
        let (w_re_step, w_im_step) = (angle.cos(), angle.sin());
        let mut start = 0;
        while start < N_FFT {
            let (mut wr, mut wi) = (1.0f32, 0.0f32);
            for k in 0..half {
                let u = start + k;
                let v = u + half;
                let tr = wr * re[v] - wi * im[v];
                let ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
                let nwr = wr * w_re_step - wi * w_im_step;
                wi = wr * w_im_step + wi * w_re_step;
                wr = nwr;
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / N_FFT as f32;
        for i in 0..N_FFT {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

pub fn stft(samples: &[f32]) -> Vec<[f32; FREQ_BINS * 2]> {
    let window = sqrt_hann_window();
    let pad = N_FFT / 2;
    let mut padded = vec![0.0f32; samples.len() + 2 * pad];
    padded[pad..pad + samples.len()].copy_from_slice(samples);
    let num_frames = (padded.len().saturating_sub(N_FFT)) / HOP_LENGTH + 1;
    let mut frames = Vec::with_capacity(num_frames);
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];
    for frame_idx in 0..num_frames {
        let start = frame_idx * HOP_LENGTH;
        for i in 0..N_FFT {
            re[i] = padded[start + i] * window[i];
            im[i] = 0.0;
        }
        fft512(&mut re, &mut im, false);
        let mut bins = [0.0f32; FREQ_BINS * 2];
        for b in 0..FREQ_BINS {
            bins[b * 2] = re[b];
            bins[b * 2 + 1] = im[b];
        }
        frames.push(bins);
    }
    frames
}

pub fn istft(frames: &[[f32; FREQ_BINS * 2]], output_len: usize) -> Vec<f32> {
    if frames.is_empty() {
        return vec![0.0; output_len];
    }
    let window = sqrt_hann_window();
    let pad = N_FFT / 2;
    let total_len = (frames.len() - 1) * HOP_LENGTH + N_FFT;
    let mut output = vec![0.0f32; total_len];
    let mut window_sum = vec![0.0f32; total_len];
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];

    for (frame_idx, bins) in frames.iter().enumerate() {
        for b in 0..FREQ_BINS {
            re[b] = bins[b * 2];
            im[b] = bins[b * 2 + 1];
        }
        for b in 1..(FREQ_BINS - 1) {
            re[N_FFT - b] = bins[b * 2];
            im[N_FFT - b] = -bins[b * 2 + 1];
        }
        fft512(&mut re, &mut im, true);
        let start = frame_idx * HOP_LENGTH;
        for i in 0..N_FFT {
            output[start + i] += re[i] * window[i];
            window_sum[start + i] += window[i] * window[i];
        }
    }
    for i in 0..total_len {
        if window_sum[i] > 1e-8 {
            output[i] /= window_sum[i];
        }
    }
    let end = (pad + output_len).min(total_len);
    let mut result = if pad < end {
        output[pad..end].to_vec()
    } else {
        vec![0.0; output_len]
    };
    result.resize(output_len, 0.0);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_istft_roundtrip() {
        let input: Vec<f32> = (0..4096)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / 16000.0).sin() * 0.5)
            .collect();
        let out = istft(&stft(&input), input.len());
        let max_err = input
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "stft/istft max_err={max_err}");
    }

    #[test]
    fn gtcrn_gguf_loads_and_enhances() {
        let Ok(gguf_path) = std::env::var("VOXASR_TEST_GTCRN_GGUF") else {
            return;
        };
        let bytes = std::fs::read(&gguf_path).unwrap();
        let model = Gtcrn::from_bytes(&bytes).unwrap();
        let input: Vec<f32> = (0..16000)
            .map(|i| (2.0 * PI * 300.0 * i as f32 / 16000.0).sin() * 0.25)
            .collect();
        let out = model.enhance(&input);
        assert_eq!(out.len(), input.len());
        assert!(out.iter().all(|v| v.is_finite()));

        // Optional parity check against a reference f32 dump (generated by onnxruntime).
        if let (Ok(in_bin), Ok(ref_bin)) = (
            std::env::var("VOXASR_TEST_GTCRN_IN"),
            std::env::var("VOXASR_TEST_GTCRN_REF"),
        ) {
            let read_f32 = |p: &str| -> Vec<f32> {
                std::fs::read(p)
                    .unwrap()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            };
            let frames_in = read_f32(&in_bin);
            let frames_ref = read_f32(&ref_bin);
            let mut st = GtcrnState::new();
            let mut got = Vec::with_capacity(frames_in.len());
            for chunk in frames_in.as_chunks::<{ FREQ_BINS * 2 }>().0 {
                got.extend_from_slice(&model.enhance_frame(&mut st, chunk));
            }
            let max_diff = got
                .iter()
                .zip(frames_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("GTCRN parity vs ONNX ({} floats): max_abs_diff={max_diff:.6}", got.len());
            assert!(max_diff < 1e-3, "GTCRN parity failed: max_abs_diff={max_diff}");
        }
    }
}
