//! The TDT decoder on the GPU. The predictor LSTM, the predictor half of
//! the joint and the joint output layer run as small kernels next to the
//! encoder output, so nothing but a few integers crosses to the host per
//! step. The greedy loop itself stays on the host (tdt::greedy): each call
//! that needs new logits records one batch that ends with the argmax of a
//! window of up to WINDOW frames (blank steps that land in the window need
//! no GPU work at all), submits it, and reads back two numbers per frame.

use voxasr_core::gguf::{self, Gguf, TensorSource, TYPE_F16};
use voxasr_core::ops::{Buf, Ops, Weight};
use voxasr_core::tdt::JointSource;
use crate::vk::VkOps;
use crate::vkffi;

const K_GEMV: u32 = 10;
const K_DEC_STEP: u32 = 11;
const K_ARGMAX: u32 = 12;

/// Frames of joint output computed per batch.
pub const WINDOW: usize = 8;
const STAGE_RESULTS: u64 = 63 << 20;
const STAGE_ZEROS: u64 = 62 << 20;

pub struct VkTdt {
    hidden: usize,
    jh: usize,
    vocab: usize,
    n_out: usize,
    blank: usize,
    embed: Weight,
    lstm_w: Vec<Weight>,
    lstm_b: Vec<Weight>,
    pred_w: Weight,
    pred_b: Weight,
    out_w: Weight,
    out_b: Weight,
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

fn push_addr(p: &mut Vec<u32>, a: u64) {
    p.push((a & 0xffff_ffff) as u32);
    p.push((a >> 32) as u32);
}

fn f16_index(g: &Gguf, name: &str, dims: &[u64]) -> Result<usize, String> {
    let i = g.expect(name, dims)?;
    if g.tensors[i].dtype != TYPE_F16 {
        return Err(format!("{}: the GPU decoder needs F16", name));
    }
    Ok(i)
}

/// A resident F16 matrix: a view of the bulk-loaded file if there is one.
fn matrix(g: &Gguf, src: &dyn TensorSource, ops: &mut VkOps, name: &str, dims: &[u64], rows: usize, cols: usize) -> Result<Weight, String> {
    let i = f16_index(g, name, dims)?;
    if let Some(w) = ops.weight_in_file(g.tensors[i].start, rows, cols) {
        return Ok(w);
    }
    let b = g.tensor_vec(src, i)?;
    Ok(ops.weight_f16(&[&b], rows, cols))
}

impl VkTdt {
    pub fn load(g: &Gguf, src: &dyn TensorSource, ops: &mut VkOps) -> Result<VkTdt, String> {
        let hidden = g.get_u64("stt.parakeet.predictor.hidden")? as usize;
        let layers = g.get_u64("stt.parakeet.predictor.n_layers")? as usize;
        let vocab = g.get_u64("stt.parakeet.predictor.vocab")? as usize;
        let jh = g.get_u64("stt.parakeet.joint.hidden")? as usize;
        let extra = g.get_u64("stt.parakeet.joint.num_extra_outputs")? as usize;
        let blank = g.get_u64("tokenizer.ggml.blank_token_id")? as usize;
        let n_out = vocab + extra;
        let h64 = hidden as u64;
        if 2 * hidden * 1 > 5120 || WINDOW * jh > 5120 {
            return Err(String::from("decoder too wide for the GEMV kernel"));
        }
        let embed = matrix(g, src, ops, "pred.embed.weight", &[h64, vocab as u64], vocab, hidden)?;
        let mut lstm_w: Vec<Weight> = Vec::new();
        let mut lstm_b: Vec<Weight> = Vec::new();
        let mut l = 0;
        while l < layers {
            let wx = g.tensor_vec(src, f16_index(g, &format!("pred.lstm.{}.Wx", l), &[h64, 4 * h64])?)?;
            let wh = g.tensor_vec(src, f16_index(g, &format!("pred.lstm.{}.Wh", l), &[h64, 4 * h64])?)?;
            // Row r of the fused matrix is Wx row r then Wh row r.
            let row = hidden * 2;
            let mut fused: Vec<u8> = Vec::with_capacity(4 * hidden * 2 * row);
            let mut r = 0;
            while r < 4 * hidden {
                let mut i = 0;
                while i < row {
                    fused.push(wx[r * row + i]);
                    i += 1;
                }
                let mut i = 0;
                while i < row {
                    fused.push(wh[r * row + i]);
                    i += 1;
                }
                r += 1;
            }
            lstm_w.push(ops.weight_f16(&[&fused], 4 * hidden, 2 * hidden));
            let bi = g.expect(&format!("pred.lstm.{}.bias", l), &[4 * h64])?;
            let b = gguf::to_f32(g, src, bi)?;
            lstm_b.push(ops.weight_f32(&b, 1, 4 * hidden));
            l += 1;
        }
        let pred_w = matrix(g, src, ops, "joint.pred.weight", &[h64, jh as u64], jh, hidden)?;
        let pbi = g.expect("joint.pred.bias", &[jh as u64])?;
        let pred_b = ops.weight_f32(&gguf::to_f32(g, src, pbi)?, 1, jh);
        let out_w = matrix(g, src, ops, "joint.out.weight", &[jh as u64, n_out as u64], n_out, jh)?;
        let obi = g.expect("joint.out.bias", &[n_out as u64])?;
        let out_b = ops.weight_f32(&gguf::to_f32(g, src, obi)?, 1, n_out);
        let mut h: Vec<Buf> = Vec::new();
        let mut c: Vec<Buf> = Vec::new();
        let mut l = 0;
        while l < layers {
            h.push(ops.buffer(hidden));
            c.push(ops.buffer(hidden));
            l += 1;
        }
        Ok(VkTdt {
            hidden,
            jh,
            vocab,
            n_out,
            blank,
            embed,
            lstm_w,
            lstm_b,
            pred_w,
            pred_b,
            out_w,
            out_b,
            h,
            c,
            xh: ops.buffer(2 * hidden),
            gates: ops.buffer(4 * hidden),
            g: ops.buffer(hidden),
            pg: ops.buffer(jh),
            z: ops.buffer(WINDOW * jh),
            logits: ops.buffer(WINDOW * n_out),
            res: ops.buffer(2 * WINDOW),
        })
    }

    pub fn source<'a>(&'a self, ops: &'a mut VkOps, enc_proj: Buf, t_len: usize) -> VkJoint<'a> {
        VkJoint { d: self, ops, enc_proj, t_len, ws: 0, wl: 0, res: vec![0.0f32; 2 * WINDOW] }
    }
}

pub struct VkJoint<'a> {
    d: &'a VkTdt,
    ops: &'a mut VkOps,
    enc_proj: Buf,
    t_len: usize,
    ws: usize,
    wl: usize,
    res: Vec<f32>,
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
        self.ops.dispatch(K_GEMV, &p, ((w.rows + 31) / 32) as u32, 1, 1);
    }

    fn step(&mut self, op: u32, bufs: [u64; 5], n: usize, token: usize, count: usize, threads: usize) {
        let mut p: Vec<u32> = Vec::with_capacity(14);
        let mut i = 0;
        while i < 5 {
            push_addr(&mut p, bufs[i]);
            i += 1;
        }
        p.push(op);
        p.push(n as u32);
        p.push(token as u32);
        p.push(count as u32);
        self.ops.dispatch(K_DEC_STEP, &p, ((threads + 255) / 256) as u32, 1, 1);
    }

    /// Record the predictor on `token`, from (and into) the state on the GPU.
    fn predict(&mut self, token: usize) {
        let d = self.d;
        let hd = d.hidden;
        let layers = d.lstm_w.len();
        let emb = self.ops.waddr(&d.embed);
        let h0 = self.ops.baddr(d.h[0]);
        let xh = self.ops.baddr(d.xh);
        self.step(0, [emb, h0, xh, 0, 0], hd, token, 0, hd);
        let mut l = 0;
        while l < layers {
            self.gemv(&d.lstm_w[l], d.xh, d.gates, &d.lstm_b[l], 1, false);
            let gates = self.ops.baddr(d.gates);
            let hl = self.ops.baddr(d.h[l]);
            let cl = self.ops.baddr(d.c[l]);
            if l + 1 < layers {
                let next = self.ops.baddr(d.h[l + 1]);
                self.step(1, [gates, hl, cl, xh, next], hd, 0, 1, hd);
            } else {
                let g = self.ops.baddr(d.g);
                self.step(1, [gates, hl, cl, 0, g], hd, 0, 0, hd);
            }
            l += 1;
        }
        self.gemv(&d.pred_w, d.g, d.pg, &d.pred_b, 1, false);
    }

    /// Record the joint over frames t.., submit, and read the decisions.
    fn window(&mut self, t: usize) {
        let d = self.d;
        let mut wl = WINDOW;
        if wl > self.t_len - t {
            wl = self.t_len - t;
        }
        let e = self.ops.baddr(self.enc_proj);
        let pg = self.ops.baddr(d.pg);
        let z = self.ops.baddr(d.z);
        self.step(2, [e, pg, z, 0, 0], d.jh, t, wl, wl * d.jh);
        self.gemv(&d.out_w, d.z, d.logits, &d.out_b, wl, false);
        let mut p: Vec<u32> = Vec::with_capacity(7);
        push_addr(&mut p, self.ops.baddr(d.logits));
        push_addr(&mut p, self.ops.baddr(d.res));
        p.push(d.n_out as u32);
        p.push(d.vocab as u32);
        p.push((d.n_out - d.vocab) as u32);
        self.ops.dispatch(K_ARGMAX, &p, wl as u32, 1, 1);
        self.ops.record_copy(true, d.res, STAGE_RESULTS, 2 * wl);
        self.ops.flush();
        if vkffi::stage_read(self.ops.h, STAGE_RESULTS, &mut self.res[..2 * wl]) != 0 {
            self.ops.fail("stage read");
        }
        self.ws = t;
        self.wl = wl;
    }
}

impl<'a> JointSource for VkJoint<'a> {
    fn start(&mut self, t: usize) {
        let d = self.d;
        let zeros = vec![0.0f32; d.hidden];
        if vkffi::stage_write(self.ops.h, STAGE_ZEROS, &zeros) != 0 {
            self.ops.fail("stage zeros");
        }
        let mut l = 0;
        while l < d.h.len() {
            self.ops.record_copy(false, d.h[l], STAGE_ZEROS, d.hidden);
            self.ops.record_copy(false, d.c[l], STAGE_ZEROS, d.hidden);
            l += 1;
        }
        self.predict(d.blank);
        self.window(t);
    }

    fn emit(&mut self, token: usize, t: usize) {
        self.predict(token);
        self.wl = 0;
        let _ = t;
    }

    fn query(&mut self, t: usize) -> (usize, usize) {
        if t < self.ws || t >= self.ws + self.wl {
            self.window(t);
        }
        let i = t - self.ws;
        (self.res[2 * i] as usize, self.res[2 * i + 1] as usize)
    }
}
