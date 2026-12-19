//! The CPU backend: weights as F32 vectors, activations as F32 vectors, and
//! each op run at once by the kernels in `kernels.rs` on `threads` threads.

use crate::gguf::f16_to_f32;
use crate::kernels;
use crate::ops::{s2_len, Act, Buf, DType, Ops, Weight};
use std::sync::{Barrier, RwLock};
use std::time::Instant;

pub struct CpuOps {
    pub threads: usize,
    bufs: Vec<Vec<f32>>,
    /// Row-major weights; empty for matrices kept only as panels.
    weights: Vec<Vec<f32>>,
    /// Panel-packed matrices (see kernels::pack_panels), for matmul.
    packed: Vec<Vec<f32>>,
    /// Per-thread GEMM tiles, reused across calls.
    tiles: Vec<RwLock<Vec<f32>>>,
    prof_names: Vec<&'static str>,
    prof_ms: Vec<f64>,
    prof_calls: Vec<usize>,
}

impl CpuOps {
    pub fn new(threads: usize) -> CpuOps {
        CpuOps { threads, bufs: Vec::new(), weights: Vec::new(), packed: Vec::new(), tiles: Vec::new(), prof_names: Vec::new(), prof_ms: Vec::new(), prof_calls: Vec::new() }
    }

    fn note(&mut self, name: &'static str, t: Instant) {
        let dt = t.elapsed().as_secs_f64() * 1000.0;
        let mut i = 0;
        while i < self.prof_names.len() {
            if self.prof_names[i] == name {
                self.prof_ms[i] += dt;
                self.prof_calls[i] += 1;
                return;
            }
            i += 1;
        }
        self.prof_names.push(name);
        self.prof_ms.push(dt);
        self.prof_calls.push(1);
    }

    fn take(&mut self, b: Buf) -> Vec<f32> {
        std::mem::replace(&mut self.bufs[b.id as usize], Vec::new())
    }

    fn give(&mut self, b: Buf, v: Vec<f32>) {
        self.bufs[b.id as usize] = v;
    }

    /// Threads worth using for an op that touches `work` values: spawning
    /// costs tens of microseconds, so small ops run on fewer threads.
    fn threads_for(&self, work: usize) -> usize {
        let t = work / 65536 + 1;
        if t < self.threads {
            t
        } else {
            self.threads
        }
    }

    fn store_weight(&mut self, v: Vec<f32>, rows: usize, cols: usize) -> Weight {
        let id = self.weights.len() as u32;
        if rows % kernels::PANEL == 0 && cols >= 64 {
            self.packed.push(kernels::pack_panels(&v, rows, cols));
            self.weights.push(Vec::new());
        } else {
            self.packed.push(Vec::new());
            self.weights.push(v);
        }
        Weight { id, rows, cols, dtype: DType::F32 }
    }
}

impl Ops for CpuOps {
    fn name(&self) -> String {
        format!("cpu ({} threads)", self.threads)
    }

    fn weight_f16(&mut self, parts: &[&[u8]], rows: usize, cols: usize) -> Weight {
        let mut v: Vec<f32> = Vec::with_capacity(rows * cols);
        for part in parts {
            let n = part.len() / 2;
            let mut i = 0;
            while i < n {
                v.push(f16_to_f32((part[2 * i] as u16) | ((part[2 * i + 1] as u16) << 8)));
                i += 1;
            }
        }
        assert!(v.len() == rows * cols, "weight_f16: size mismatch");
        self.store_weight(v, rows, cols)
    }

    fn weight_f32(&mut self, data: &[f32], rows: usize, cols: usize) -> Weight {
        assert!(data.len() == rows * cols, "weight_f32: size mismatch");
        let mut v: Vec<f32> = Vec::with_capacity(data.len());
        for &x in data {
            v.push(x);
        }
        self.store_weight(v, rows, cols)
    }

    fn weights_done(&mut self) {}

    fn buffer(&mut self, len: usize) -> Buf {
        let id = self.bufs.len() as u32;
        self.bufs.push(vec![0.0f32; len]);
        Buf { id, len, off: 0 }
    }

    fn write(&mut self, b: Buf, data: &[f32]) {
        let dst = &mut self.bufs[b.id as usize];
        let mut i = 0;
        while i < data.len() {
            dst[i] = data[i];
            i += 1;
        }
    }

    fn read(&mut self, b: Buf, out: &mut [f32]) {
        let src = &self.bufs[b.id as usize];
        let mut i = 0;
        while i < out.len() {
            out[i] = src[i];
            i += 1;
        }
    }

    fn matmul(&mut self, x: Buf, w: &Weight, bias: Option<&Weight>, out: Buf, m: usize, act: Act, accumulate: f32) {
        let t0 = Instant::now();
        assert!(x.id != out.id);
        let n = w.rows;
        let k = w.cols;
        assert!(x.len >= m * k && out.len >= m * n, "matmul: buffer too small");
        assert!(!self.packed[w.id as usize].is_empty(), "matmul: weight is not packed");
        let panels = n / kernels::PANEL;
        let mut nt = self.threads;
        if nt > panels {
            nt = panels;
        }
        if nt < 1 {
            nt = 1;
        }
        let per = (panels + nt - 1) / nt;
        let nt = (panels + per - 1) / per;
        while self.tiles.len() < nt {
            self.tiles.push(RwLock::new(Vec::new()));
        }
        let mut ti = 0;
        while ti < nt {
            let need = m * per * kernels::PANEL;
            let mut g = self.tiles[ti].write().unwrap();
            if g.len() < need {
                g.resize(need, 0.0);
            }
            ti += 1;
        }
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..x.off + m * k];
            let pk = &self.packed[w.id as usize];
            let bs: Option<&[f32]> = match bias {
                Some(b) => Some(&self.weights[b.id as usize]),
                None => None,
            };
            let tiles = &self.tiles;
            let barrier = Barrier::new(nt);
            let rows_per = (m + nt - 1) / nt;
            // Each worker computes its panels for all rows, then, after the
            // barrier, writes its own rows of the output from every tile.
            let work = |t: usize, chunk: &mut [f32]| {
                let p0 = t * per;
                let mut p1 = p0 + per;
                if p1 > panels {
                    p1 = panels;
                }
                {
                    let mut tile = tiles[t].write().unwrap();
                    kernels::gemm_panels(xs, m, k, pk, p0, p1, &mut tile[..m * (p1 - p0) * kernels::PANEL]);
                }
                barrier.wait();
                let r0 = t * rows_per;
                let rows = chunk.len() / n;
                let mut u = 0;
                while u < nt {
                    let q0 = u * per;
                    let mut q1 = q0 + per;
                    if q1 > panels {
                        q1 = panels;
                    }
                    let tile = tiles[u].read().unwrap();
                    let nc = (q1 - q0) * kernels::PANEL;
                    kernels::scatter_tile(&tile, nc, q0 * kernels::PANEL, r0, rows, n, bs, act, accumulate, chunk);
                    u += 1;
                }
            };
            let workr = &work;
            std::thread::scope(|s| {
                let mut rest: &mut [f32] = &mut o[..m * n];
                let mut t = 0;
                while t < nt {
                    let mut rows = rows_per;
                    if t * rows_per >= m {
                        rows = 0;
                    } else if rows > m - t * rows_per {
                        rows = m - t * rows_per;
                    }
                    let r = rest;
                    let (head, tail) = r.split_at_mut(rows * n);
                    rest = tail;
                    let tt = t;
                    if t + 1 == nt {
                        workr(tt, head);
                    } else {
                        s.spawn(move || workr(tt, head));
                    }
                    t += 1;
                }
            });
        }
        self.give(out, o);
        self.note("matmul", t0);
    }

    fn layer_norm(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, gamma: &Weight, beta: &Weight, eps: f32) {
        let t0 = Instant::now();
        assert!(x.id != out.id);
        let nt = self.threads_for(rows * cols);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize];
            let g = &self.weights[gamma.id as usize];
            let b = &self.weights[beta.id as usize];
            let f = |first: usize, chunk: &mut [f32]| {
                let r = chunk.len() / cols;
                kernels::layer_norm_rows(&xs[first * cols..(first + r) * cols], r, cols, g, b, eps, chunk);
            };
            kernels::par_chunks(&mut o[..rows * cols], cols, rows, nt, &f);
        }
        self.give(out, o);
        self.note("layer_norm", t0);
    }

    fn glu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        let t0 = Instant::now();
        assert!(x.id != out.id);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize];
            let mut r = 0;
            while r < rows {
                let mut c = 0;
                while c < cols {
                    let a = xs[r * 2 * cols + c];
                    let g = xs[r * 2 * cols + cols + c];
                    o[r * cols + c] = a * kernels::sigmoid(g);
                    c += 1;
                }
                r += 1;
            }
        }
        self.give(out, o);
        self.note("glu", t0);
    }

    fn dwconv1d_bn_silu(&mut self, x: Buf, out: Buf, t: usize, c: usize, w: &Weight, scale: &Weight, shift: &Weight) {
        let t0 = Instant::now();
        assert!(x.id != out.id);
        let kw = w.cols;
        let half = (kw - 1) / 2;
        let nt = self.threads_for(t * c * kw);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize];
            let ws = &self.weights[w.id as usize];
            let sc = &self.weights[scale.id as usize];
            let sh = &self.weights[shift.id as usize];
            // Kernel transposed to [tap][channel] so the channel loop is contiguous.
            let mut wt = vec![0.0f32; kw * c];
            let mut ch = 0;
            while ch < c {
                let mut q = 0;
                while q < kw {
                    wt[q * c + ch] = ws[ch * kw + q];
                    q += 1;
                }
                ch += 1;
            }
            let wtr = &wt;
            let f = |first: usize, chunk: &mut [f32]| {
                let rows = chunk.len() / c;
                let mut r = 0;
                while r < rows {
                    let ti = first + r;
                    let mut ch = 0;
                    while ch < c {
                        chunk[r * c + ch] = 0.0;
                        ch += 1;
                    }
                    let mut q = 0;
                    while q < kw {
                        if ti + q >= half && ti + q - half < t {
                            let src = (ti + q - half) * c;
                            let mut ch = 0;
                            while ch < c {
                                chunk[r * c + ch] += wtr[q * c + ch] * xs[src + ch];
                                ch += 1;
                            }
                        }
                        q += 1;
                    }
                    let mut ch = 0;
                    while ch < c {
                        chunk[r * c + ch] = kernels::silu(chunk[r * c + ch] * sc[ch] + sh[ch]);
                        ch += 1;
                    }
                    r += 1;
                }
            };
            kernels::par_chunks(&mut o[..t * c], c, t, nt, &f);
        }
        self.give(out, o);
        self.note("dwconv1d_bn_silu", t0);
    }

    fn rel_attention(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize) {
        let t0 = Instant::now();
        let d = heads * dk;
        let mut o = self.take(out);
        {
            let q = &self.bufs[qkv.id as usize];
            let p = &self.bufs[pos.id as usize];
            let uu = &self.weights[u.id as usize];
            let vv = &self.weights[v.id as usize];
            let f = |first: usize, chunk: &mut [f32]| {
                let rows = chunk.len() / d;
                kernels::rel_attention_rows(q, p, uu, vv, t, heads, dk, first, rows, chunk);
            };
            kernels::par_chunks(&mut o[..t * d], d, t, self.threads, &f);
        }
        self.give(out, o);
        self.note("rel_attention", t0);
    }

    fn conv2d_s2_relu(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight) {
        let t0 = Instant::now();
        let c = w.rows;
        let t_out = s2_len(t_in);
        let f_out = s2_len(f_in);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize];
            let ws = &self.weights[w.id as usize];
            let bs = &self.weights[bias.id as usize];
            let mut wt = vec![0.0f32; 9 * c];
            let mut ch = 0;
            while ch < c {
                let mut q = 0;
                while q < 9 {
                    wt[q * c + ch] = ws[ch * 9 + q];
                    q += 1;
                }
                ch += 1;
            }
            let wtr = &wt;
            let f = |first: usize, chunk: &mut [f32]| {
                let rows = chunk.len() / (f_out * c);
                let mut r = 0;
                while r < rows {
                    let to = first + r;
                    let mut fo = 0;
                    while fo < f_out {
                        let base = (r * f_out + fo) * c;
                        let mut ch = 0;
                        while ch < c {
                            chunk[base + ch] = bs[ch];
                            ch += 1;
                        }
                        let mut kh = 0;
                        while kh < 3 {
                            let ti = 2 * to + kh;
                            if ti >= 1 && ti - 1 < t_in {
                                let mut kx = 0;
                                while kx < 3 {
                                    let fi = 2 * fo + kx;
                                    if fi >= 1 && fi - 1 < f_in {
                                        let xv = xs[(ti - 1) * f_in + fi - 1];
                                        let wb = (kh * 3 + kx) * c;
                                        let mut ch = 0;
                                        while ch < c {
                                            chunk[base + ch] += wtr[wb + ch] * xv;
                                            ch += 1;
                                        }
                                    }
                                    kx += 1;
                                }
                            }
                            kh += 1;
                        }
                        let mut ch = 0;
                        while ch < c {
                            if chunk[base + ch] < 0.0 {
                                chunk[base + ch] = 0.0;
                            }
                            ch += 1;
                        }
                        fo += 1;
                    }
                    r += 1;
                }
            };
            kernels::par_chunks(&mut o[..t_out * f_out * c], f_out * c, t_out, self.threads, &f);
        }
        self.give(out, o);
        self.note("conv2d_s2_relu", t0);
    }

    fn dwconv2d_s2(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, w: &Weight, bias: &Weight) {
        let t0 = Instant::now();
        let t_out = s2_len(t_in);
        let f_out = s2_len(f_in);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize];
            let ws = &self.weights[w.id as usize];
            let bs = &self.weights[bias.id as usize];
            let mut wt = vec![0.0f32; 9 * c];
            let mut ch = 0;
            while ch < c {
                let mut q = 0;
                while q < 9 {
                    wt[q * c + ch] = ws[ch * 9 + q];
                    q += 1;
                }
                ch += 1;
            }
            let wtr = &wt;
            let f = |first: usize, chunk: &mut [f32]| {
                let rows = chunk.len() / (f_out * c);
                let mut r = 0;
                while r < rows {
                    let to = first + r;
                    let mut fo = 0;
                    while fo < f_out {
                        let base = (r * f_out + fo) * c;
                        let mut ch = 0;
                        while ch < c {
                            chunk[base + ch] = bs[ch];
                            ch += 1;
                        }
                        let mut kh = 0;
                        while kh < 3 {
                            let ti = 2 * to + kh;
                            if ti >= 1 && ti - 1 < t_in {
                                let mut kx = 0;
                                while kx < 3 {
                                    let fi = 2 * fo + kx;
                                    if fi >= 1 && fi - 1 < f_in {
                                        let src = ((ti - 1) * f_in + fi - 1) * c;
                                        let wb = (kh * 3 + kx) * c;
                                        let mut ch = 0;
                                        while ch < c {
                                            chunk[base + ch] += wtr[wb + ch] * xs[src + ch];
                                            ch += 1;
                                        }
                                    }
                                    kx += 1;
                                }
                            }
                            kh += 1;
                        }
                        fo += 1;
                    }
                    r += 1;
                }
            };
            kernels::par_chunks(&mut o[..t_out * f_out * c], f_out * c, t_out, self.threads, &f);
        }
        self.give(out, o);
        self.note("dwconv2d_s2", t0);
    }

    fn flush(&mut self) {}

    fn take_profile(&mut self) -> String {
        let mut out = String::new();
        let mut i = 0;
        while i < self.prof_names.len() {
            out.push_str(&format!("  {:<18} {:>8.2} ms {:>6} calls\n", self.prof_names[i], self.prof_ms[i], self.prof_calls[i]));
            i += 1;
        }
        self.prof_names.clear();
        self.prof_ms.clear();
        self.prof_calls.clear();
        out
    }
}
