//! Token-and-Duration Transducer greedy decoding (Xu et al., "Efficient
//! Sequence Transduction by Jointly Predicting Tokens and Durations", 2023),
//! with NeMo's RNNT prediction network (embedding + LSTM stack, blank used as
//! the start symbol) and joint network (enc proj + pred proj, activation,
//! output layer over vocab+blank followed by the duration logits).
//!
//! The greedy loop is shared by every backend ([`greedy`] over a
//! [`JointSource`]); [`CpuJoint`] runs the predictor and the joint on the
//! CPU, with the encoder half of the joint computed for all frames
//! beforehand (`enc_proj`, [T][joint_hidden]).

use crate::cpu::matvec;
use crate::kernels::{self, KernelSet, PANEL};
use crate::ops::Act;
use crate::par::Parallel;

/// A row-major `[n][k]` f32 matrix packed into panels for `cpu::matvec`.
pub struct PackedF32 {
    pub n: usize,
    pub k: usize,
    pub np: usize,
    pub data: Vec<f32>,
}

impl PackedF32 {
    pub fn new(w: &[f32], n: usize, k: usize) -> PackedF32 {
        PackedF32::new_on(w, n, k, &crate::par::Serial)
    }

    /// As `new`, packing the panels on `par`.
    pub fn new_on(w: &[f32], n: usize, k: usize, par: &dyn Parallel) -> PackedF32 {
        let np = kernels::panel_count(n);
        let mut data = vec![0.0f32; np * k * PANEL];
        crate::par::rows_mut(par, &mut data, k * PANEL, np, par.threads(), &|first, chunk| {
            for (i, panel) in chunk.chunks_mut(k * PANEL).enumerate() {
                kernels::pack_panel_f32(w, n, k, first + i, panel);
            }
        });
        PackedF32 { n, k, np, data }
    }

    pub fn empty() -> PackedF32 {
        PackedF32 { n: 0, k: 0, np: 0, data: Vec::new() }
    }

    /// `y = x . W^T + bias`.
    pub fn gemv(&self, ks: &KernelSet, par: &dyn Parallel, x: &[f32], bias: &[f32], y: &mut [f32]) {
        matvec(ks, par, &x[..self.k], &self.data, self.n, self.k, self.np, Some(bias), Act::None, 0.0, &mut y[..self.n]);
    }
}

pub struct Lstm {
    /// [4h][in + h]: each gate row is its input weights then its recurrent
    /// weights, so one GEMV over [x; h] gives all gate pre-activations.
    pub w: PackedF32,
    pub bias: Vec<f32>, // [4h], input and hidden biases summed
}

impl Lstm {
    pub fn new(wx: &[f32], wh: &[f32], bias: Vec<f32>, input: usize, hidden: usize, par: &dyn Parallel) -> Lstm {
        let k = input + hidden;
        let mut w = vec![0.0f32; 4 * hidden * k];
        let mut r = 0;
        while r < 4 * hidden {
            let mut c = 0;
            while c < input {
                w[r * k + c] = wx[r * input + c];
                c += 1;
            }
            let mut c = 0;
            while c < hidden {
                w[r * k + input + c] = wh[r * hidden + c];
                c += 1;
            }
            r += 1;
        }
        Lstm { w: PackedF32::new_on(&w, 4 * hidden, k, par), bias }
    }
}

pub struct TdtHead {
    pub hidden: usize,
    pub joint_hidden: usize,
    pub vocab: usize, // tokens including blank
    pub blank: usize,
    pub durations: Vec<usize>,
    pub max_symbols: usize,
    pub embed: Vec<f32>, // [vocab][hidden]
    pub lstm: Vec<Lstm>,
    pub pred_w: PackedF32, // [joint_hidden][hidden]
    pub pred_b: Vec<f32>,
    pub out_w: PackedF32, // [vocab + n_dur][joint_hidden]
    pub out_b: Vec<f32>,
}

/// Preallocated decoder state; nothing is allocated per step.
pub struct DecodeState {
    h: Vec<Vec<f32>>,
    c: Vec<Vec<f32>>,
    h_new: Vec<Vec<f32>>,
    c_new: Vec<Vec<f32>>,
    gates: Vec<f32>,
    xh: Vec<f32>,
    g: Vec<f32>,
    g_new: Vec<f32>,
    pg: Vec<f32>,
    pg_new: Vec<f32>,
    z: Vec<f32>,
    logits: Vec<f32>,
}

impl TdtHead {
    pub fn state(&self) -> DecodeState {
        let n = self.lstm.len();
        let mut h = Vec::new();
        let mut c = Vec::new();
        let mut h2 = Vec::new();
        let mut c2 = Vec::new();
        let mut i = 0;
        while i < n {
            h.push(vec![0.0f32; self.hidden]);
            c.push(vec![0.0f32; self.hidden]);
            h2.push(vec![0.0f32; self.hidden]);
            c2.push(vec![0.0f32; self.hidden]);
            i += 1;
        }
        DecodeState {
            h,
            c,
            h_new: h2,
            c_new: c2,
            gates: vec![0.0f32; 4 * self.hidden],
            xh: vec![0.0f32; 2 * self.hidden],
            g: vec![0.0f32; self.hidden],
            g_new: vec![0.0f32; self.hidden],
            pg: vec![0.0f32; self.joint_hidden],
            pg_new: vec![0.0f32; self.joint_hidden],
            z: vec![0.0f32; self.joint_hidden],
            logits: vec![0.0f32; self.out_b.len()],
        }
    }

    /// One prediction-network step from `token` and (h, c) into (h_new,
    /// c_new), g_new and pg_new (the predictor half of the joint).
    fn predict(&self, s: &mut DecodeState, token: usize, ks: &KernelSet, par: &dyn Parallel) {
        let hd = self.hidden;
        let mut layer = 0;
        while layer < self.lstm.len() {
            let l = &self.lstm[layer];
            let mut j = 0;
            while j < hd {
                s.xh[j] = if layer == 0 { self.embed[token * hd + j] } else { s.h_new[layer - 1][j] };
                s.xh[hd + j] = s.h[layer][j];
                j += 1;
            }
            l.w.gemv(ks, par, &s.xh, &l.bias, &mut s.gates);
            // PyTorch gate order: input, forget, cell, output.
            let mut j = 0;
            while j < hd {
                let gi = kernels::sigmoid(s.gates[j]);
                let gf = kernels::sigmoid(s.gates[hd + j]);
                let gg = kernels::tanh(s.gates[2 * hd + j]);
                let go = kernels::sigmoid(s.gates[3 * hd + j]);
                let c = gf * s.c[layer][j] + gi * gg;
                s.c_new[layer][j] = c;
                s.h_new[layer][j] = go * kernels::tanh(c);
                j += 1;
            }
            layer += 1;
        }
        let last = self.lstm.len() - 1;
        let mut j = 0;
        while j < hd {
            s.g_new[j] = s.h_new[last][j];
            j += 1;
        }
        self.pred_w.gemv(ks, par, &s.g_new, &self.pred_b, &mut s.pg_new);
    }

    fn accept(&self, s: &mut DecodeState) {
        let mut layer = 0;
        while layer < self.lstm.len() {
            let mut j = 0;
            while j < self.hidden {
                s.h[layer][j] = s.h_new[layer][j];
                s.c[layer][j] = s.c_new[layer][j];
                j += 1;
            }
            layer += 1;
        }
        let mut j = 0;
        while j < self.hidden {
            s.g[j] = s.g_new[j];
            j += 1;
        }
        let mut j = 0;
        while j < self.joint_hidden {
            s.pg[j] = s.pg_new[j];
            j += 1;
        }
    }

    /// Logits for frame row `e` (already projected) and predictor output `pg`.
    fn joint(&self, s: &mut DecodeState, e: &[f32], use_new: bool, ks: &KernelSet, par: &dyn Parallel) {
        let jh = self.joint_hidden;
        let mut j = 0;
        while j < jh {
            let p = if use_new { s.pg_new[j] } else { s.pg[j] };
            let v = e[j] + p;
            s.z[j] = if v > 0.0 { v } else { 0.0 };
            j += 1;
        }
        self.out_w.gemv(ks, par, &s.z, &self.out_b, &mut s.logits);
    }

    /// Greedy TDT decoding over `t` frames of `enc_proj` ([t][joint_hidden]).
    pub fn decode(&self, s: &mut DecodeState, enc_proj: &[f32], t: usize, ks: &KernelSet, par: &dyn Parallel) -> Vec<usize> {
        let trace = std::env::var("VOXASR_TRACE_DECODE").map(|v| v == "1").unwrap_or(false);
        let mut src = CpuJoint { head: self, s, enc_proj, ks, par, trace };
        greedy(&mut src, t, self.blank, &self.durations, self.max_symbols)
    }
}

/// Where the greedy loop gets its decisions from: the predictor state and
/// the joint network, on whichever device holds them.
pub trait JointSource {
    /// Reset the predictor and run it on the start symbol.
    fn start(&mut self, t: usize);
    /// Run the predictor on an emitted token from the accepted state, and
    /// accept the result. `t` is the current frame.
    fn emit(&mut self, token: usize, t: usize);
    /// (token, duration index) with the largest logits at frame `t`, under
    /// the current predictor output. Ties go to the lowest index.
    fn query(&mut self, t: usize) -> (usize, usize);
    /// Whether the source has failed (a device error); the loop then stops.
    fn failed(&self) -> bool {
        false
    }
}

/// Greedy TDT decoding (NeMo's GreedyTDTInfer loop semantics).
pub fn greedy(src: &mut dyn JointSource, t: usize, blank: usize, durations: &[usize], max_symbols: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    src.start(0);
    let mut time = 0;
    while time < t {
        let mut symbols = 0;
        let mut need_loop = true;
        while need_loop && symbols < max_symbols {
            let (best, bd) = src.query(time);
            if src.failed() || bd >= durations.len() {
                return out;
            }
            let mut skip = durations[bd];
            if best == blank {
                if skip == 0 {
                    skip = 1;
                }
            } else {
                out.push(best);
                src.emit(best, time);
            }
            symbols += 1;
            time += skip;
            need_loop = skip == 0;
        }
        if symbols == max_symbols {
            time += 1;
        }
    }
    out
}

/// The CPU joint source: the predictor and joint run on demand, one frame
/// at a time.
pub struct CpuJoint<'a> {
    head: &'a TdtHead,
    s: &'a mut DecodeState,
    enc_proj: &'a [f32],
    ks: &'a KernelSet,
    par: &'a dyn Parallel,
    trace: bool,
}

impl<'a> JointSource for CpuJoint<'a> {
    fn start(&mut self, _t: usize) {
        let h = self.head;
        let mut layer = 0;
        while layer < h.lstm.len() {
            let mut j = 0;
            while j < h.hidden {
                self.s.h[layer][j] = 0.0;
                self.s.c[layer][j] = 0.0;
                j += 1;
            }
            layer += 1;
        }
        // The start symbol is blank, whose embedding row is the pad row; the
        // state after it is where the first emitted token's step starts.
        h.predict(self.s, h.blank, self.ks, self.par);
        h.accept(self.s);
    }

    fn emit(&mut self, token: usize, _t: usize) {
        self.head.predict(self.s, token, self.ks, self.par);
        self.head.accept(self.s);
    }

    fn query(&mut self, t: usize) -> (usize, usize) {
        let h = self.head;
        let jh = h.joint_hidden;
        let e = &self.enc_proj[t * jh..(t + 1) * jh];
        h.joint(self.s, e, false, self.ks, self.par);
        let n_tok = h.vocab;
        let n_dur = h.durations.len();
        let l = &self.s.logits;
        let mut best = 0;
        let mut j = 1;
        while j < n_tok {
            if l[j] > l[best] {
                best = j;
            }
            j += 1;
        }
        let mut bd = 0;
        let mut j = 1;
        while j < n_dur {
            if l[n_tok + j] > l[n_tok + bd] {
                bd = j;
            }
            j += 1;
        }
        if self.trace {
            let mut second = if best == 0 { 1 } else { 0 };
            for j in 0..n_tok {
                if j != best && l[j] > l[second] {
                    second = j;
                }
            }
            eprintln!("decode t={} tok={} second={} margin={:.4}", t, best, second, l[best] - l[second]);
        }
        (best, bd)
    }
}
