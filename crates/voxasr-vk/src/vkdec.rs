//! The TDT decoder on the GPU. The predictor LSTM, the predictor half of
//! the joint and the joint output layer run as small kernels next to the
//! encoder output, so nothing but a few integers crosses to the host per
//! step. The greedy loop itself stays on the host (`tdt::greedy`): each call
//! that needs new logits records one batch that ends with the argmax of a
//! window of up to WINDOW frames (blank steps that land in the window need
//! no GPU work at all), submits it, and reads back two numbers per frame.
//!
//! [`VkTdtWeights`] belongs to the model; [`VkTdtState`] (the LSTM state
//! and scratch buffers) to a session.

use crate::vk::{push_addr, VkLoader, VkOps, K_ARGMAX, K_DEC_STEP, K_GEMV_F16, K_GEMV_Q8};
use voxasr_core::gguf::{self, Gguf, TensorSource, TYPE_F16, TYPE_Q8_0};
use voxasr_core::ops::{ArenaId, Buf, DType, EngineError, Ops, Weight, WeightSink};
use voxasr_core::tdt::{HeadDims, JointSource};

/// Frames of joint output computed per batch.
pub const WINDOW: usize = 8;

pub struct VkTdtWeights {
    hidden: usize,
    jh: usize,
    vocab: usize,
    n_out: usize,
    blank: usize,
    embed: Weight,
    /// The embedding is f32 rows (a Q8_0 model's, dequantized), not f16.
    embed_f32: bool,
    lstm_w: Vec<Weight>,
    lstm_b: Vec<Weight>,
    pred_w: Weight,
    pred_b: Weight,
    out_w: Weight,
    out_b: Weight,
}

fn f16_index(g: &Gguf, name: &str, dims: &[u64]) -> Result<usize, String> {
    let i = g.expect(name, dims)?;
    if g.tensors[i].dtype != TYPE_F16 {
        return Err(format!("{}: the GPU decoder needs F16", name));
    }
    Ok(i)
}

/// A matrix for the GEMV kernels: Q8_0 stays Q8_0, F16 is a view of the
/// bulk-loaded file, anything else becomes F16.
fn matrix(g: &Gguf, src: &dyn TensorSource, ops: &mut VkLoader, name: &str, dims: &[u64], rows: usize, cols: usize) -> Result<Weight, String> {
    let i = g.expect(name, dims)?;
    if g.tensors[i].dtype == TYPE_Q8_0 {
        let b = g.tensor_vec(src, i)?;
        return ops.weight_q8_0(&[&b], rows, cols).map_err(|e| e.to_string());
    }
    if g.tensors[i].dtype == TYPE_F16 {
        if let Some(w) = ops.weight_in_file(g.tensors[i].start, rows, cols, DType::F16) {
            return Ok(w);
        }
        let b = g.tensor_vec(src, i)?;
        return ops.weight_f16(&[&b], rows, cols).map_err(|e| e.to_string());
    }
    let v = gguf::to_f32(g, src, i)?;
    let b = voxasr_core::selftest::to_f16_bytes(&v);
    ops.weight_f16(&[&b], rows, cols).map_err(|e| e.to_string())
}

fn f16_bytes(g: &Gguf, src: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Vec<u8>, String> {
    let i = g.expect(name, dims)?;
    if g.tensors[i].dtype == TYPE_F16 {
        return g.tensor_vec(src, f16_index(g, name, dims)?);
    }
    Ok(voxasr_core::selftest::to_f16_bytes(&gguf::to_f32(g, src, i)?))
}

impl VkTdtWeights {
    pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut VkLoader) -> Result<VkTdtWeights, String> {
        Self::load_dims(g, src, ops, &voxasr_core::parakeet::head_dims(g)?)
    }

    /// The decoder for a head of sizes `dims` (the tensor names are the
    /// same in every transducer GGUF; the size keys are not).
    pub fn load_dims(g: &Gguf, src: &dyn TensorSource, ops: &mut VkLoader, dims: &HeadDims) -> Result<VkTdtWeights, String> {
        let (hidden, layers, vocab, jh, extra, blank) = (dims.hidden, dims.layers, dims.vocab, dims.joint_hidden, dims.extra, dims.blank);
        let n_out = vocab + extra;
        let h64 = hidden as u64;
        if 2 * hidden > 5120 || WINDOW * jh > 5120 {
            return Err(String::from("decoder too wide for the GEMV kernel"));
        }
        let ei = g.expect("pred.embed.weight", &[h64, vocab as u64])?;
        let embed_f32 = g.tensors[ei].dtype == TYPE_Q8_0;
        let embed = if embed_f32 {
            ops.weight_f32(&gguf::to_f32(g, src, ei)?, vocab, hidden).map_err(|e| e.to_string())?
        } else {
            matrix(g, src, ops, "pred.embed.weight", &[h64, vocab as u64], vocab, hidden)?
        };
        let mut lstm_w: Vec<Weight> = Vec::new();
        let mut lstm_b: Vec<Weight> = Vec::new();
        for l in 0..layers {
            let (nx, nh) = (format!("pred.lstm.{}.Wx", l), format!("pred.lstm.{}.Wh", l));
            let xi = g.expect(&nx, &[h64, 4 * h64])?;
            let hi = g.expect(&nh, &[h64, 4 * h64])?;
            let q8 = g.tensors[xi].dtype == TYPE_Q8_0 && g.tensors[hi].dtype == TYPE_Q8_0 && hidden.is_multiple_of(32);
            let (wx, wh, row) = if q8 {
                (g.tensor_vec(src, xi)?, g.tensor_vec(src, hi)?, hidden / 32 * 34)
            } else {
                (f16_bytes(g, src, &nx, &[h64, 4 * h64])?, f16_bytes(g, src, &nh, &[h64, 4 * h64])?, hidden * 2)
            };
            // Row r of the fused matrix is Wx row r then Wh row r (whole
            // Q8_0 blocks, so the fused rows are Q8_0 rows too).
            let mut fused: Vec<u8> = Vec::with_capacity(4 * hidden * 2 * row);
            for r in 0..4 * hidden {
                fused.extend_from_slice(&wx[r * row..(r + 1) * row]);
                fused.extend_from_slice(&wh[r * row..(r + 1) * row]);
            }
            let w = if q8 { ops.weight_q8_0(&[&fused], 4 * hidden, 2 * hidden) } else { ops.weight_f16(&[&fused], 4 * hidden, 2 * hidden) };
            lstm_w.push(w.map_err(|e| e.to_string())?);
            let bi = g.expect(&format!("pred.lstm.{}.bias", l), &[4 * h64])?;
            lstm_b.push(ops.weight_f32(&gguf::to_f32(g, src, bi)?, 1, 4 * hidden).map_err(|e| e.to_string())?);
        }
        let pred_w = matrix(g, src, ops, "joint.pred.weight", &[h64, jh as u64], jh, hidden)?;
        let pbi = g.expect("joint.pred.bias", &[jh as u64])?;
        let pred_b = ops.weight_f32(&gguf::to_f32(g, src, pbi)?, 1, jh).map_err(|e| e.to_string())?;
        let out_w = matrix(g, src, ops, "joint.out.weight", &[jh as u64, n_out as u64], n_out, jh)?;
        let obi = g.expect("joint.out.bias", &[n_out as u64])?;
        let out_b = ops.weight_f32(&gguf::to_f32(g, src, obi)?, 1, n_out).map_err(|e| e.to_string())?;
        Ok(VkTdtWeights { hidden, jh, vocab, n_out, blank, embed, embed_f32, lstm_w, lstm_b, pred_w, pred_b, out_w, out_b })
    }
}

/// A session's decoder buffers.
pub struct VkTdtState {
    pub arena: ArenaId,
    h: Vec<Buf>,
    c: Vec<Buf>,
    xh: Buf,
    gates: Buf,
    g: Buf,
    pg: Buf,
    z: Buf,
    logits: Buf,
    res: Buf,
}

impl VkTdtState {
    pub fn new(w: &VkTdtWeights, ops: &mut VkOps) -> Result<VkTdtState, EngineError> {
        let a = ops.arena_create();
        let mut h = Vec::new();
        let mut c = Vec::new();
        for _ in 0..w.lstm_w.len() {
            h.push(ops.buffer(a, w.hidden)?);
            c.push(ops.buffer(a, w.hidden)?);
        }
        Ok(VkTdtState {
            arena: a,
            h,
            c,
            xh: ops.buffer(a, 2 * w.hidden)?,
            gates: ops.buffer(a, 4 * w.hidden)?,
            g: ops.buffer(a, w.hidden)?,
            pg: ops.buffer(a, w.jh)?,
            z: ops.buffer(a, WINDOW * w.jh)?,
            logits: ops.buffer(a, WINDOW * w.n_out)?,
            res: ops.buffer(a, 2 * WINDOW)?,
        })
    }

    pub fn source<'a>(&'a self, w: &'a VkTdtWeights, ops: &'a mut VkOps, enc_proj: Buf, t_len: usize) -> VkJoint<'a> {
        VkJoint { w, s: self, ops, enc_proj, t_len, ws: 0, wl: 0, res: vec![0.0f32; 2 * WINDOW], error: None }
    }
}

pub struct VkJoint<'a> {
    w: &'a VkTdtWeights,
    s: &'a VkTdtState,
    ops: &'a mut VkOps,
    enc_proj: Buf,
    t_len: usize,
    ws: usize,
    wl: usize,
    res: Vec<f32>,
    /// The first failure; the greedy loop then sees blanks to the end.
    pub error: Option<EngineError>,
}

impl<'a> VkJoint<'a> {
    fn gemv(&mut self, w: &Weight, x: Buf, y: Buf, bias: &Weight, rows_b: usize, relu: bool) {
        let mut p: Vec<u32> = Vec::with_capacity(12);
        push_addr(&mut p, self.ops.waddr(w));
        push_addr(&mut p, self.ops.baddr(x));
        push_addr(&mut p, self.ops.baddr(y));
        push_addr(&mut p, self.ops.waddr(bias));
        p.push(w.rows as u32);
        p.push(w.cols as u32);
        p.push(rows_b as u32);
        p.push(if relu { 3 } else { 1 });
        let kernel = if w.dtype == DType::Q8_0 {
            push_addr(&mut p, self.ops.wscale(w));
            K_GEMV_Q8
        } else {
            K_GEMV_F16
        };
        self.ops.dispatch(kernel, &p, ((w.rows + 31) / 32) as u32, 1, 1, (w.rows * w.cols * rows_b) as f64);
    }

    fn step(&mut self, op: u32, bufs: [u64; 5], n: usize, token: usize, count: usize, threads: usize) {
        let mut p: Vec<u32> = Vec::with_capacity(14);
        for b in bufs {
            push_addr(&mut p, b);
        }
        p.push(op);
        p.push(n as u32);
        p.push(token as u32);
        p.push(count as u32);
        self.ops.dispatch(K_DEC_STEP, &p, ((threads + 255) / 256) as u32, 1, 1, threads as f64);
    }

    /// Record the predictor on `token`, from (and into) the state on the GPU.
    fn predict(&mut self, token: usize) {
        let (w, s) = (self.w, self.s);
        let hd = w.hidden;
        let layers = w.lstm_w.len();
        let emb = self.ops.waddr(&w.embed);
        let h0 = self.ops.baddr(s.h[0]);
        let xh = self.ops.baddr(s.xh);
        self.step(0, [emb, h0, xh, 0, 0], hd, token, if w.embed_f32 { 1 } else { 0 }, hd);
        for l in 0..layers {
            self.gemv(&w.lstm_w[l], s.xh, s.gates, &w.lstm_b[l], 1, false);
            let gates = self.ops.baddr(s.gates);
            let hl = self.ops.baddr(s.h[l]);
            let cl = self.ops.baddr(s.c[l]);
            if l + 1 < layers {
                let next = self.ops.baddr(s.h[l + 1]);
                self.step(1, [gates, hl, cl, xh, next], hd, 0, 1, hd);
            } else {
                let g = self.ops.baddr(s.g);
                self.step(1, [gates, hl, cl, 0, g], hd, 0, 0, hd);
            }
        }
        self.gemv(&w.pred_w, s.g, s.pg, &w.pred_b, 1, false);
    }

    fn fail(&mut self, e: EngineError) {
        if self.error.is_none() {
            self.error = Some(e);
        }
        // Blank, with the largest duration index: the loop ends quickly.
        for i in 0..WINDOW {
            self.res[2 * i] = self.w.blank as f32;
            self.res[2 * i + 1] = 0.0;
        }
    }

    /// Record the joint over frames t.., submit, and read the decisions.
    fn window(&mut self, t: usize) {
        let (w, s) = (self.w, self.s);
        let wl = WINDOW.min(self.t_len - t);
        self.ws = t;
        self.wl = wl;
        if self.error.is_some() {
            return;
        }
        let e = self.ops.baddr(self.enc_proj);
        let pg = self.ops.baddr(s.pg);
        let z = self.ops.baddr(s.z);
        self.step(2, [e, pg, z, 0, 0], w.jh, t, wl, wl * w.jh);
        self.gemv(&w.out_w, s.z, s.logits, &w.out_b, wl, false);
        let mut p: Vec<u32> = Vec::with_capacity(7);
        push_addr(&mut p, self.ops.baddr(s.logits));
        push_addr(&mut p, self.ops.baddr(s.res));
        p.push(w.n_out as u32);
        p.push(w.vocab as u32);
        p.push((w.n_out - w.vocab) as u32);
        self.ops.dispatch(K_ARGMAX, &p, wl as u32, 1, 1, (wl * w.n_out) as f64);
        let at = self.ops.decode_staging();
        self.ops.record_copy(true, s.res, at, 2 * wl);
        if let Err(e) = self.ops.flush() {
            self.fail(e);
            return;
        }
        let mut res = std::mem::take(&mut self.res);
        let r = self.ops.stage_read(at, &mut res[..2 * wl]);
        self.res = res;
        if let Err(e) = r {
            self.fail(e);
        }
    }
}

impl<'a> JointSource for VkJoint<'a> {
    fn start(&mut self, t: usize) {
        let (w, s) = (self.w, self.s);
        let zeros = vec![0.0f32; w.hidden];
        let at = self.ops.decode_staging() + (DECODE_ZEROS as u64);
        if let Err(e) = self.ops.stage_write(at, &zeros) {
            self.fail(e);
        }
        for l in 0..s.h.len() {
            self.ops.record_copy(false, s.h[l], at, w.hidden);
            self.ops.record_copy(false, s.c[l], at, w.hidden);
        }
        self.predict(w.blank);
        self.window(t);
    }

    fn emit(&mut self, token: usize, _t: usize) {
        if self.error.is_none() {
            self.predict(token);
        }
        self.wl = 0;
    }

    fn failed(&self) -> bool {
        self.error.is_some()
    }

    fn query(&mut self, t: usize) -> (usize, usize) {
        if t < self.ws || t >= self.ws + self.wl {
            self.window(t);
        }
        if self.error.is_some() {
            return (self.w.blank, 0);
        }
        let i = t - self.ws;
        (self.res[2 * i] as usize, self.res[2 * i + 1] as usize)
    }
}

/// Offset of the zero vector inside the decoder's staging area.
const DECODE_ZEROS: usize = 32 << 10;
