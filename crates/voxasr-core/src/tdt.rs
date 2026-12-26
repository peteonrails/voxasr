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

use crate::cpu::{matvec, matvec_f16, matvec_q8w};
use crate::kernels::{self, KernelSet, PANEL};
use crate::ops::Act;
use crate::par::Parallel;

/// Panel data of a [`Packed`] matrix.
pub enum PanelData {
    F32(Vec<f32>),
    /// Binary16 bits, widened in the kernels: half the bytes per decode step.
    F16(Vec<u16>),
    /// Q8_0 in the decoder's layout (`kernels::pack_panel_q8w`), dequantized
    /// exactly in the kernels: about a quarter of the bytes.
    Q8 { q: Vec<i8>, d: Vec<f32> },
}

/// A row-major `[n][k]` matrix packed into panels for `cpu::matvec`.
pub struct Packed {
    pub n: usize,
    pub k: usize,
    pub np: usize,
    pub data: PanelData,
}

impl Packed {
    pub fn new(w: &[f32], n: usize, k: usize) -> Packed {
        Packed::new_on(w, n, k, &crate::par::Serial)
    }

    /// As `new`, packing the panels on `par`.
    pub fn new_on(w: &[f32], n: usize, k: usize, par: &dyn Parallel) -> Packed {
        let np = kernels::panel_count(n);
        let mut data = vec![0.0f32; np * k * PANEL];
        crate::par::rows_mut(par, &mut data, k * PANEL, np, par.threads(), &|first, chunk| {
            for (i, panel) in chunk.chunks_mut(k * PANEL).enumerate() {
                kernels::pack_panel_f32(w, n, k, first + i, panel);
            }
        });
        Packed { n, k, np, data: PanelData::F32(data) }
    }

    /// A binary16 matrix (as bits), kept binary16.
    pub fn new_f16_on(w: &[u16], n: usize, k: usize, par: &dyn Parallel) -> Packed {
        let np = kernels::panel_count(n);
        let mut data = vec![0u16; np * k * PANEL];
        crate::par::rows_mut(par, &mut data, k * PANEL, np, par.threads(), &|first, chunk| {
            for (i, panel) in chunk.chunks_mut(k * PANEL).enumerate() {
                kernels::pack_panel_u16(w, n, k, first + i, panel);
            }
        });
        Packed { n, k, np, data: PanelData::F16(data) }
    }

    /// A Q8_0 matrix (ggml blocks of 34 bytes per 32 values, rows of `k`),
    /// kept Q8_0. `k` must be a multiple of 32.
    pub fn new_q8_on(bytes: &[u8], n: usize, k: usize, par: &dyn Parallel) -> Packed {
        let np = kernels::panel_count(n);
        let mut q = vec![0i8; np * k * PANEL];
        let mut d = vec![0.0f32; np * (k / 32) * PANEL];
        crate::par::rows_mut(par, &mut q, k * PANEL, np, par.threads(), &|first, chunk| {
            for (i, panel) in chunk.chunks_mut(k * PANEL).enumerate() {
                kernels::pack_panel_q8w(bytes, n, k, first + i, Some(panel), None);
            }
        });
        for p in 0..np {
            kernels::pack_panel_q8w(bytes, n, k, p, None, Some(&mut d[p * (k / 32) * PANEL..(p + 1) * (k / 32) * PANEL]));
        }
        Packed { n, k, np, data: PanelData::Q8 { q, d } }
    }

    pub fn empty() -> Packed {
        Packed { n: 0, k: 0, np: 0, data: PanelData::F32(Vec::new()) }
    }

    /// `y = x . W^T + bias`.
    pub fn gemv(&self, ks: &KernelSet, par: &dyn Parallel, x: &[f32], bias: &[f32], y: &mut [f32]) {
        match &self.data {
            PanelData::F32(d) => matvec(ks, par, &x[..self.k], d, self.n, self.k, self.np, Some(bias), Act::None, 0.0, &mut y[..self.n]),
            PanelData::F16(d) => matvec_f16(ks, par, &x[..self.k], d, self.n, self.k, self.np, Some(bias), Act::None, 0.0, &mut y[..self.n]),
            PanelData::Q8 { q, d } => matvec_q8w(ks, par, &x[..self.k], q, d, self.n, self.k, self.np, Some(bias), Act::None, 0.0, &mut y[..self.n]),
        }
    }

    /// Rows per call and panels per call of the kernel that runs this
    /// matrix over a window of rows: `block_f32` for f32, `tile_f16` for
    /// binary16, `tile_q8w` for Q8_0. Either way each output is one FMA chain over `k` from
    /// zero, the chain `matvec4` computes.
    fn window_shape(&self, ks: &KernelSet) -> (usize, usize) {
        match &self.data {
            PanelData::F32(_) => (ks.block_rows, ks.block_panels),
            PanelData::F16(_) | PanelData::Q8 { .. } => (ks.tile_rows, 1),
        }
    }
}

/// `[rows][input + hidden]`: each row is its input weights then its
/// recurrent weights.
fn interleave<T: Copy + Default>(wx: &[T], wh: &[T], rows: usize, input: usize, hidden: usize) -> Vec<T> {
    let k = input + hidden;
    let mut w = vec![T::default(); rows * k];
    for r in 0..rows {
        w[r * k..r * k + input].copy_from_slice(&wx[r * input..(r + 1) * input]);
        w[r * k + input..(r + 1) * k].copy_from_slice(&wh[r * hidden..(r + 1) * hidden]);
    }
    w
}

pub struct Lstm {
    /// [4h][in + h]: each gate row is its input weights then its recurrent
    /// weights, so one GEMV over [x; h] gives all gate pre-activations.
    pub w: Packed,
    pub bias: Vec<f32>, // [4h], input and hidden biases summed
}

impl Lstm {
    pub fn new(wx: &[f32], wh: &[f32], bias: Vec<f32>, input: usize, hidden: usize, par: &dyn Parallel) -> Lstm {
        let w = interleave(wx, wh, 4 * hidden, input, hidden);
        Lstm { w: Packed::new_on(&w, 4 * hidden, input + hidden, par), bias }
    }

    /// As `new` for Q8_0 weights (rows of ggml blocks), kept Q8_0; `input`
    /// and `hidden` must be multiples of 32.
    pub fn new_q8(wx: &[u8], wh: &[u8], bias: Vec<f32>, input: usize, hidden: usize, par: &dyn Parallel) -> Lstm {
        // A row's blocks are self-contained, so rows join at block boundaries.
        let (bx, bh) = (input / 32 * 34, hidden / 32 * 34);
        let w = interleave(wx, wh, 4 * hidden, bx, bh);
        Lstm { w: Packed::new_q8_on(&w, 4 * hidden, input + hidden, par), bias }
    }

    /// As `new` for binary16 weights (as bits), kept binary16.
    pub fn new_f16(wx: &[u16], wh: &[u16], bias: Vec<f32>, input: usize, hidden: usize, par: &dyn Parallel) -> Lstm {
        let w = interleave(wx, wh, 4 * hidden, input, hidden);
        Lstm { w: Packed::new_f16_on(&w, 4 * hidden, input + hidden, par), bias }
    }
}

/// The transducer head's sizes, from a model's GGUF keys.
#[derive(Clone, Debug)]
pub struct HeadDims {
    /// Prediction network width (embedding and LSTM).
    pub hidden: usize,
    pub layers: usize,
    /// Tokens including blank.
    pub vocab: usize,
    pub joint_hidden: usize,
    /// TDT duration outputs after the tokens (0 for a plain RNN-T).
    pub extra: usize,
    pub blank: usize,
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
    pub pred_w: Packed, // [joint_hidden][hidden]
    pub pred_b: Vec<f32>,
    pub out_w: Packed, // [vocab + n_dur][joint_hidden]
    pub out_b: Vec<f32>,
}

/// Preallocated decoder state; nothing is allocated per step.
#[derive(Default)]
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
    /// The joint for a window of frames: inputs packed `[jh][rows]`, logits
    /// as `[groups][rows][16 * panels]` tiles, and each frame's decision.
    wz: Vec<f32>,
    wlogits: Vec<f32>,
    wres: Vec<(usize, usize)>,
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
            wz: Vec::new(),
            wlogits: Vec::new(),
            wres: Vec::new(),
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

    /// Rows in a window of the joint (see `joint_window`).
    fn window_rows(&self, ks: &KernelSet) -> usize {
        self.out_w.window_shape(ks).0
    }

    /// Decisions for frames `t0 .. t0 + rows` (at most `window_rows`) under
    /// the accepted predictor output: the joint's output layer for all of
    /// them in one pass over its weights (`block_f32` or `tile_f16`, so each
    /// logit is the same FMA chain `matvec4` computes), then an argmax per
    /// frame.
    fn joint_window(&self, s: &mut DecodeState, enc_proj: &[f32], t0: usize, rows: usize, ks: &KernelSet, par: &dyn Parallel) {
        let jh = self.joint_hidden;
        let w = &self.out_w;
        let (r, bp) = w.window_shape(ks);
        let groups = w.np / bp;
        let tile = r * PANEL * bp;
        s.wz.clear();
        s.wz.resize(jh * r, 0.0);
        for j in 0..rows {
            let e = &enc_proj[(t0 + j) * jh..(t0 + j + 1) * jh];
            for c in 0..jh {
                let v = e[c] + s.pg[c];
                s.wz[c * r + j] = if v > 0.0 { v } else { 0.0 };
            }
        }
        s.wlogits.clear();
        s.wlogits.resize(groups * tile, 0.0);
        {
            let wz: &[f32] = &s.wz;
            let jobs = par.threads().min(groups).max(1);
            let per = (groups + jobs - 1) / jobs;
            let mut sizes = Vec::with_capacity(jobs);
            let mut g = 0;
            while g < groups {
                let n = per.min(groups - g);
                sizes.push(n * tile);
                g += n;
            }
            let slots = crate::par::Slots::new(&mut s.wlogits, &sizes);
            let span = jh * PANEL * bp;
            par.run(slots.len(), &|j| {
                let Some(out) = slots.take(j) else { return };
                for (i, y) in out.chunks_mut(tile).enumerate() {
                    let p = (j * per + i) * bp;
                    match &w.data {
                        PanelData::F32(d) => (ks.block_f32)(wz, &d[p * jh * PANEL..p * jh * PANEL + span], y),
                        PanelData::F16(d) => (ks.tile_f16)(wz, &d[p * jh * PANEL..p * jh * PANEL + span], y),
                        PanelData::Q8 { q, d } => {
                            let ds = (jh / 32) * PANEL;
                            (ks.tile_q8w)(wz, &q[p * jh * PANEL..(p + 1) * jh * PANEL], &d[p * ds..(p + 1) * ds], y)
                        }
                    }
                }
            });
        }
        s.wres.clear();
        s.wres.resize(rows, (usize::MAX, 0));
    }

    /// The decision for row `j` of the last window (computed on first use).
    fn window_decision(&self, s: &mut DecodeState, j: usize, ks: &KernelSet) -> (usize, usize) {
        if s.wres[j].0 != usize::MAX {
            return s.wres[j];
        }
        let (r, bp) = self.out_w.window_shape(ks);
        let gw = PANEL * bp;
        let tile = r * gw;
        let n_tok = self.vocab;
        let n_out = self.out_b.len();
        // Logit c of row j, plus its bias; ties go to the lowest index.
        let (mut best, mut bv) = (0usize, f32::NEG_INFINITY);
        let (mut bd, mut dv) = (0usize, f32::NEG_INFINITY);
        let mut c = 0;
        let mut g = 0;
        while c < n_out {
            let row = &s.wlogits[g * tile + j * gw..g * tile + (j + 1) * gw];
            let n = gw.min(n_out - c);
            for i in 0..n {
                let v = row[i] + self.out_b[c + i];
                if c + i < n_tok {
                    if v > bv {
                        best = c + i;
                        bv = v;
                    }
                } else if v > dv {
                    bd = c + i - n_tok;
                    dv = v;
                }
            }
            c += n;
            g += 1;
        }
        s.wres[j] = (best, bd);
        (best, bd)
    }

    /// Greedy TDT decoding over `t` frames of `enc_proj` ([t][joint_hidden]).
    pub fn decode(&self, s: &mut DecodeState, enc_proj: &[f32], t: usize, ks: &KernelSet, par: &dyn Parallel) -> Vec<Emission> {
        self.decode_continue(s, enc_proj, 0, t, true, ks, par).0
    }

    /// Streaming greedy TDT/RNNT decoding over `enc_proj` (`t` frames, starting
    /// at `start_t`). When `init` is true the predictor LSTM state is reset and
    /// primed with the blank start symbol; when false it continues from `s`.
    /// Returns `(emissions, frame_carry)` where `frame_carry` is how many
    /// frames past `t` the last duration step advanced.
    pub fn decode_continue(
        &self,
        s: &mut DecodeState,
        enc_proj: &[f32],
        start_t: usize,
        t: usize,
        init: bool,
        ks: &KernelSet,
        par: &dyn Parallel,
    ) -> (Vec<Emission>, usize) {
        let trace = std::env::var("VOXASR_TRACE_DECODE").map(|v| v == "1").unwrap_or(false);
        let window = std::env::var("VOXASR_DECODE_WINDOW").map(|v| v != "0").unwrap_or(true);
        let mut src = CpuJoint { head: self, s, enc_proj, t_len: t, ks, par, trace: trace || !window, ws: 0, wl: 0, fresh: true };
        greedy_continue(&mut src, start_t, t, self.blank, &self.durations, self.max_symbols, init)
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

/// One emitted token: the encoder frame it was emitted at and the duration
/// (in frames) the joint predicted with it, which may be 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Emission {
    pub token: usize,
    pub frame: usize,
    pub duration: usize,
}

/// Greedy TDT decoding (NeMo's GreedyTDTInfer loop semantics).
pub fn greedy(src: &mut dyn JointSource, t: usize, blank: usize, durations: &[usize], max_symbols: usize) -> Vec<Emission> {
    greedy_continue(src, 0, t, blank, durations, max_symbols, true).0
}

/// Stateful greedy TDT/RNNT decoding over `[start_t, t)`.
///
/// When `init` is true, `src.start(0)` resets and primes the predictor. When
/// `init` is false, decoding resumes from the predictor's live state. Returns
/// `(emissions, frame_carry)` where `frame_carry = time.saturating_sub(t)` is
/// the starting frame offset for the next chunk.
pub fn greedy_continue(
    src: &mut dyn JointSource,
    start_t: usize,
    t: usize,
    blank: usize,
    durations: &[usize],
    max_symbols: usize,
    init: bool,
) -> (Vec<Emission>, usize) {
    let mut out: Vec<Emission> = Vec::new();
    if init {
        src.start(0);
    }
    let mut time = start_t;
    while time < t {
        let mut symbols = 0;
        let mut need_loop = true;
        while need_loop && symbols < max_symbols {
            let (best, bd) = src.query(time);
            if src.failed() || bd >= durations.len() {
                return (out, 0);
            }
            let mut skip = durations[bd];
            if best == blank {
                if skip == 0 {
                    skip = 1;
                }
            } else {
                out.push(Emission { token: best, frame: time, duration: skip });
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
    (out, time.saturating_sub(t))
}

/// The CPU joint source: the predictor and joint run on demand, one frame
/// at a time.
pub struct CpuJoint<'a> {
    head: &'a TdtHead,
    s: &'a mut DecodeState,
    enc_proj: &'a [f32],
    t_len: usize,
    ks: &'a KernelSet,
    par: &'a dyn Parallel,
    trace: bool,
    /// The window of frames whose decisions are known: [ws, ws + wl).
    ws: usize,
    wl: usize,
    /// No query since the predictor last changed.
    fresh: bool,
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
        self.wl = 0;
        self.fresh = true;
    }

    fn emit(&mut self, token: usize, _t: usize) {
        self.head.predict(self.s, token, self.ks, self.par);
        self.head.accept(self.s);
        self.wl = 0;
        self.fresh = true;
    }

    fn query(&mut self, t: usize) -> (usize, usize) {
        // The first query after the predictor changes is often followed by
        // an emit, so it gets one frame. Later ones are in a run of blanks:
        // a window of frames then shares one pass over the weights.
        let first = self.fresh;
        self.fresh = false;
        if !self.trace && !first {
            if t < self.ws || t >= self.ws + self.wl {
                let rows = self.head.window_rows(self.ks).min(self.t_len - t);
                self.head.joint_window(self.s, self.enc_proj, t, rows, self.ks, self.par);
                self.ws = t;
                self.wl = rows;
            }
            return self.head.window_decision(self.s, t - self.ws, self.ks);
        }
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
