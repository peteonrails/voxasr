//! Token-and-Duration Transducer greedy decoding (Xu et al., "Efficient
//! Sequence Transduction by Jointly Predicting Tokens and Durations", 2023),
//! with NeMo's RNNT prediction network (embedding + LSTM stack, blank used as
//! the start symbol) and joint network (enc proj + pred proj, activation,
//! output layer over vocab+blank followed by the duration logits).
//!
//! Runs on the CPU for every backend. The encoder half of the joint is
//! computed for all frames beforehand (`enc_proj`, [T][joint_hidden]).

use crate::kernels;
use crate::ops::Act;

pub struct Lstm {
    /// [4h][in + h]: each gate row is its input weights then its recurrent
    /// weights, so one GEMV over [x; h] gives all gate pre-activations.
    pub w: Vec<f32>,
    pub bias: Vec<f32>, // [4h], input and hidden biases summed
}

impl Lstm {
    pub fn new(wx: &[f32], wh: &[f32], bias: Vec<f32>, input: usize, hidden: usize) -> Lstm {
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
        Lstm { w, bias }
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
    pub pred_w: Vec<f32>, // [joint_hidden][hidden]
    pub pred_b: Vec<f32>,
    pub out_w: Vec<f32>, // [vocab + n_dur][joint_hidden]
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
    fn predict(&self, s: &mut DecodeState, token: usize, threads: usize) {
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
            {
                let xh: &[f32] = &s.xh;
                let f = |first: usize, chunk: &mut [f32]| {
                    let n = chunk.len();
                    kernels::gemm(xh, 1, 2 * hd, &l.w[first * 2 * hd..(first + n) * 2 * hd], n, Some(&l.bias[first..first + n]), Act::None, 0.0, chunk);
                };
                kernels::par_chunks(&mut s.gates, 1, 4 * hd, threads, &f);
            }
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
        kernels::gemm(&s.g_new, 1, hd, &self.pred_w, self.joint_hidden, Some(&self.pred_b), Act::None, 0.0, &mut s.pg_new);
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
    fn joint(&self, s: &mut DecodeState, e: &[f32], use_new: bool, threads: usize) {
        let jh = self.joint_hidden;
        let mut j = 0;
        while j < jh {
            let p = if use_new { s.pg_new[j] } else { s.pg[j] };
            let v = e[j] + p;
            s.z[j] = if v > 0.0 { v } else { 0.0 };
            j += 1;
        }
        let z: &[f32] = &s.z;
        let ow = &self.out_w;
        let ob = &self.out_b;
        let f = |first: usize, chunk: &mut [f32]| {
            let n = chunk.len();
            kernels::gemm(z, 1, jh, &ow[first * jh..(first + n) * jh], n, Some(&ob[first..first + n]), Act::None, 0.0, chunk);
        };
        let total = s.logits.len();
        kernels::par_chunks(&mut s.logits, 1, total, threads, &f);
    }

    /// Greedy TDT decoding over `t` frames of `enc_proj` ([t][joint_hidden]).
    pub fn decode(&self, s: &mut DecodeState, enc_proj: &[f32], t: usize, threads: usize) -> Vec<usize> {
        // Reset state. The start symbol is blank, whose embedding row is the pad row.
        let mut layer = 0;
        while layer < self.lstm.len() {
            let mut j = 0;
            while j < self.hidden {
                s.h[layer][j] = 0.0;
                s.c[layer][j] = 0.0;
                j += 1;
            }
            layer += 1;
        }
        self.predict(s, self.blank, threads);
        self.accept(s);
        // The state after the start symbol is where the first emitted token's
        // predictor step starts from (NeMo stores hidden_prime from the SOS step).
        let jh = self.joint_hidden;
        let n_tok = self.vocab;
        let n_dur = self.durations.len();
        let mut out: Vec<usize> = Vec::new();
        let mut time = 0;
        while time < t {
            let e = &enc_proj[time * jh..(time + 1) * jh];
            let mut symbols = 0;
            let mut need_loop = true;
            while need_loop && symbols < self.max_symbols {
                self.joint(s, e, false, threads);
                let mut best = 0;
                let mut j = 1;
                while j < n_tok {
                    if s.logits[j] > s.logits[best] {
                        best = j;
                    }
                    j += 1;
                }
                let mut bd = 0;
                let mut j = 1;
                while j < n_dur {
                    if s.logits[n_tok + j] > s.logits[n_tok + bd] {
                        bd = j;
                    }
                    j += 1;
                }
                let mut skip = self.durations[bd];
                if best == self.blank {
                    if skip == 0 {
                        skip = 1;
                    }
                } else {
                    out.push(best);
                    // The predictor runs from the new label and the accepted state.
                    self.predict(s, best, threads);
                    self.accept(s);
                }
                symbols += 1;
                time += skip;
                need_loop = skip == 0;
            }
            if symbols == self.max_symbols {
                time += 1;
            }
        }
        out
    }
}
