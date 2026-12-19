//! The Vulkan backend. Weights are uploaded once into large device-local
//! chunks and stay F16; activations are device buffers sized by the plan.
//! Ops record dispatches into one command buffer, and `flush` submits the
//! whole batch, so a transcription is one submit plus the reads.

use voxasr_core::ops::{s2_len, Act, Buf, DType, Ops, Weight};
use crate::vkffi;

const K_GEMM_F16: u32 = 0;
const K_GEMM_F32: u32 = 1;
const K_LAYERNORM: u32 = 2;
const K_GLU: u32 = 3;
const K_DWCONV1D: u32 = 4;
const K_ATTENTION: u32 = 5;
const K_CONV2D: u32 = 6;
const K_DWCONV2D: u32 = 7;
const K_GEMM_REDUCE: u32 = 8;
const K_ATTENTION_LONG: u32 = 9;
const ATT_SHORT_T: usize = 1024;
const K_GEMM_SMALL16: u32 = 13;
const K_GEMM_SMALL32: u32 = 14;
const K_GEMM_SMALL64: u32 = 15;
/// Up to this many rows, an F16 matmul uses the bandwidth-bound kernel.
const SMALL_M: usize = 16;
const K_ATTENTION_FLASH: u32 = 16;
/// From this length on, attention uses the query-blocked online-softmax kernel.
const FLASH_T: usize = 128;
const K_GEMM_BIG4: u32 = 17;
const K_GEMM_BIG8: u32 = 18;
/// Split K until a GEMM has about this many workgroups.
const TARGET_GROUPS: usize = 320;

const CHUNK_BYTES: u64 = 512 << 20;
const ATT_MAX_T: usize = 6144;

struct WeightLoc {
    addr: u64,
}

pub struct VkOps {
    pub(crate) h: u64,
    chunk_id: u32,
    chunk_addr: u64,
    chunk_used: u64,
    chunk_size: u64,
    weights: Vec<WeightLoc>,
    bufs: Vec<(u32, u64)>, // (vk buffer id, address)
    recording: bool,
    scratch: Option<(u32, u64, usize)>, // split-K partials: (vk id, address, floats)
    /// The model file's tensor data, resident: (address, file offset it starts at, bytes).
    bulk: Option<(u64, usize, usize)>,
    pub gpu_ns: i64,
    pub dispatches: usize,
}

fn text(buf: Vec<u8>) -> String {
    match String::from_utf8(buf) {
        Ok(s) => s,
        Err(_) => String::from("?"),
    }
}

fn push_addr(p: &mut Vec<u32>, a: u64) {
    p.push((a & 0xffff_ffff) as u32);
    p.push((a >> 32) as u32);
}

fn big_m() -> usize {
    match std::env::var("VOXASR_BIG_M") {
        Ok(v) => v.parse().unwrap_or(128),
        Err(_) => 128,
    }
}

fn big_tn() -> usize {
    match std::env::var("VOXASR_BIG_TN") {
        Ok(v) => v.parse().unwrap_or(4),
        Err(_) => 4,
    }
}

fn small_target() -> usize {
    match std::env::var("VOXASR_SMALL_TARGET") {
        Ok(v) => v.parse().unwrap_or(256),
        Err(_) => 256,
    }
}

fn ceil_div(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

impl VkOps {
    pub fn new(index: u32) -> Result<VkOps, String> {
        let h = vkffi::open(index);
        if h == 0 {
            let mut buf = vec![0u8; 512];
            let n = vkffi::open_error(&mut buf);
            buf.truncate(n);
            return Err(format!("Vulkan device {}: {}", index, text(buf)));
        }
        Ok(VkOps { h, chunk_id: 0, chunk_addr: 0, chunk_used: 0, chunk_size: 0, weights: Vec::new(), bufs: Vec::new(), recording: false, scratch: None, bulk: None, gpu_ns: 0, dispatches: 0 })
    }

    /// Upload bytes [start, start + len) of the file at `path` into one
    /// resident buffer; weight_in_file then hands out views of it.
    pub fn load_bulk(&mut self, path: &str, start: usize, len: usize) -> Result<(), String> {
        let id = vkffi::alloc(self.h, len as u64);
        if id == 0 {
            return Err(String::from("cannot allocate the weight buffer"));
        }
        if vkffi::file_to_buffer(self.h, path, start as u64, len as u64, id, 0) != 0 {
            let mut buf = vec![0u8; 512];
            let n = vkffi::error(self.h, &mut buf);
            buf.truncate(n);
            return Err(format!("loading weights: {}", text(buf)));
        }
        self.bulk = Some((vkffi::address(self.h, id), start, len));
        Ok(())
    }

    pub(crate) fn fail(&self, what: &str) -> ! {
        let mut buf = vec![0u8; 512];
        let n = vkffi::error(self.h, &mut buf);
        buf.truncate(n);
        panic!("vulkan {}: {}", what, text(buf));
    }

    /// Reserve `bytes` (256-aligned) of weight memory, returning (buffer id, offset, address).
    fn reserve(&mut self, bytes: u64) -> (u32, u64, u64) {
        let need = (bytes + 255) / 256 * 256;
        if self.chunk_id == 0 || self.chunk_used + need > self.chunk_size {
            let size = if need > CHUNK_BYTES { need } else { CHUNK_BYTES };
            let id = vkffi::alloc(self.h, size);
            if id == 0 {
                self.fail("weight allocation");
            }
            self.chunk_id = id;
            self.chunk_addr = vkffi::address(self.h, id);
            self.chunk_used = 0;
            self.chunk_size = size;
        }
        let off = self.chunk_used;
        self.chunk_used += need;
        (self.chunk_id, off, self.chunk_addr + off)
    }

    pub(crate) fn waddr(&self, w: &Weight) -> u64 {
        self.weights[w.id as usize].addr
    }

    pub(crate) fn baddr(&self, b: Buf) -> u64 {
        self.bufs[b.id as usize].1 + (b.off as u64) * 4
    }

    /// The voxvk id of an activation buffer.
    pub(crate) fn vk_id(&self, b: Buf) -> u32 {
        self.bufs[b.id as usize].0
    }

    pub(crate) fn begin_batch(&mut self) {
        if !self.recording {
            if vkffi::begin(self.h) != 0 {
                self.fail("begin");
            }
            self.recording = true;
        }
    }

    /// Record a copy between a buffer and the staging area in the open batch.
    pub(crate) fn record_copy(&mut self, to_host: bool, b: Buf, staging_offset: u64, floats: usize) {
        self.begin_batch();
        let id = self.vk_id(b);
        if vkffi::copy(self.h, if to_host { 1 } else { 0 }, id, (b.off * 4) as u64, staging_offset, (floats * 4) as u64) != 0 {
            self.fail("copy");
        }
    }

    pub(crate) fn dispatch(&mut self, kernel: u32, push: &[u32], gx: u32, gy: u32, gz: u32) {
        if !self.recording {
            if vkffi::begin(self.h) != 0 {
                self.fail("begin");
            }
            self.recording = true;
        }
        if vkffi::dispatch(self.h, kernel, push, gx, gy, gz) != 0 {
            self.fail("dispatch");
        }
        self.dispatches += 1;
    }
}

impl Ops for VkOps {
    fn name(&self) -> String {
        String::from("vulkan")
    }

    fn weight_f16(&mut self, parts: &[&[u8]], rows: usize, cols: usize) -> Weight {
        assert!(cols % 2 == 0, "f16 weights need an even row length");
        let mut total: u64 = 0;
        for part in parts {
            total += part.len() as u64;
        }
        assert!(total == (rows * cols * 2) as u64, "weight_f16: size mismatch");
        let (id, off, addr) = self.reserve(total);
        let mut at = off;
        for part in parts {
            if vkffi::write(self.h, id, at, part) != 0 {
                self.fail("weight upload");
            }
            at += part.len() as u64;
        }
        let wid = self.weights.len() as u32;
        self.weights.push(WeightLoc { addr });
        Weight { id: wid, rows, cols, dtype: DType::F16 }
    }

    fn weight_f32(&mut self, data: &[f32], rows: usize, cols: usize) -> Weight {
        assert!(data.len() == rows * cols, "weight_f32: size mismatch");
        let (id, off, addr) = self.reserve((data.len() * 4) as u64);
        if vkffi::write_f32(self.h, id, off, data) != 0 {
            self.fail("weight upload");
        }
        let wid = self.weights.len() as u32;
        self.weights.push(WeightLoc { addr });
        Weight { id: wid, rows, cols, dtype: DType::F32 }
    }

    fn weight_in_file(&mut self, file_offset: usize, rows: usize, cols: usize) -> Option<Weight> {
        let (addr, start, len) = match self.bulk {
            Some(b) => b,
            None => return None,
        };
        if file_offset < start || !voxasr_core::extents::range_fits(len as u64, (file_offset - start) as u64, (rows * cols * 2) as u64) {
            return None;
        }
        if cols % 8 != 0 || (file_offset - start) % 16 != 0 {
            return None;
        }
        let wid = self.weights.len() as u32;
        self.weights.push(WeightLoc { addr: addr + (file_offset - start) as u64 });
        Some(Weight { id: wid, rows, cols, dtype: DType::F16 })
    }

    fn weights_done(&mut self) {}

    fn buffer(&mut self, len: usize) -> Buf {
        let id = vkffi::alloc(self.h, (len * 4) as u64);
        if id == 0 {
            self.fail("buffer allocation");
        }
        let addr = vkffi::address(self.h, id);
        let bid = self.bufs.len() as u32;
        self.bufs.push((id, addr));
        Buf { id: bid, len, off: 0 }
    }

    fn write(&mut self, b: Buf, data: &[f32]) {
        assert!(data.len() <= b.len);
        if self.recording {
            self.flush();
        }
        if vkffi::write_f32(self.h, self.bufs[b.id as usize].0, 0, data) != 0 {
            self.fail("write");
        }
    }

    fn upload(&mut self, b: Buf, data: &[f32]) {
        assert!(data.len() <= b.len && data.len() * 4 <= (60 << 20), "upload too large for staging");
        if self.recording {
            self.flush();
        }
        if vkffi::stage_write(self.h, 0, data) != 0 {
            self.fail("stage write");
        }
        self.record_copy(false, b, 0, data.len());
    }

    fn read(&mut self, b: Buf, out: &mut [f32]) {
        assert!(out.len() <= b.len);
        if self.recording {
            self.flush();
        }
        if vkffi::read_f32(self.h, self.bufs[b.id as usize].0, 0, out) != 0 {
            self.fail("read");
        }
    }

    fn matmul(&mut self, x: Buf, w: &Weight, bias: Option<&Weight>, out: Buf, m: usize, act: Act, accumulate: f32) {
        let n = w.rows;
        let k = w.cols;
        assert!(voxasr_core::extents::gemm_fits(x.len, out.len, m, k, n), "matmul: buffer too small");
        assert!(m > 0 && k > 0 && k % 8 == 0, "matmul: K must be a positive multiple of 8");
        let mut flags: u32 = match act {
            Act::None => 0,
            Act::Relu => 2,
            Act::Silu => 4,
        };
        let mut p: Vec<u32> = Vec::with_capacity(17);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, self.baddr(out));
        match bias {
            Some(b) => {
                flags |= 1;
                push_addr(&mut p, self.waddr(b));
            }
            None => push_addr(&mut p, 0),
        }
        if accumulate != 0.0 {
            flags |= 8;
        }
        let small = w.dtype == DType::F16 && m <= SMALL_M;
        let big = w.dtype == DType::F16 && m >= big_m();
        let big_tn = big_tn();
        let (col_tile, row_tile, k_quantum) = if small {
            (64, m, 128)
        } else if big {
            (16 * big_tn, 128, 32)
        } else {
            (64, 64, 32)
        };
        let groups = ceil_div(n, col_tile) as usize * ceil_div(m, row_tile) as usize;
        let target = if small { small_target() } else { TARGET_GROUPS };
        let mut splits = 1;
        if groups < target {
            splits = (target + groups - 1) / groups;
            if splits > k / (2 * k_quantum) {
                splits = k / (2 * k_quantum);
            }
            if splits < 1 {
                splits = 1;
            }
        }
        let kchunk = ((k + splits - 1) / splits + k_quantum - 1) / k_quantum * k_quantum;

        let splits = (k + kchunk - 1) / kchunk;
        if splits > 1 {
            let need = splits * m * n;
            let grow = match self.scratch {
                Some((_, _, have)) => have < need,
                None => true,
            };
            if grow {
                if self.recording {
                    self.flush();
                }
                let id = vkffi::alloc(self.h, (need * 4) as u64);
                if id == 0 {
                    self.fail("scratch allocation");
                }
                self.scratch = Some((id, vkffi::address(self.h, id), need));
            }
            // The partial pass writes raw sums to the scratch buffer.
            let scratch_addr = match self.scratch {
                Some((_, a, _)) => a,
                None => 0,
            };
            p[4] = (scratch_addr & 0xffff_ffff) as u32;
            p[5] = (scratch_addr >> 32) as u32;
        }
        p.push(m as u32);
        p.push(n as u32);
        p.push(k as u32);
        p.push(flags);
        p.push(k as u32);
        p.push(k as u32);
        p.push(n as u32);
        p.push(kchunk as u32);
        p.push(accumulate.to_bits());
        if big {
            let kernel = if big_tn == 8 { K_GEMM_BIG8 } else { K_GEMM_BIG4 };
            self.dispatch(kernel, &p, ceil_div(n, 16 * big_tn), ceil_div(m, 128), splits as u32);
        } else if small {
            let kernel = if m <= 16 {
                K_GEMM_SMALL16
            } else if m <= 32 {
                K_GEMM_SMALL32
            } else {
                K_GEMM_SMALL64
            };
            self.dispatch(kernel, &p, ceil_div(n, 64), 1, splits as u32);
        } else {
            let kernel = match w.dtype {
                DType::F16 => K_GEMM_F16,
                DType::F32 => K_GEMM_F32,
            };
            self.dispatch(kernel, &p, ceil_div(n, 64), ceil_div(m, 64), splits as u32);
        }
        if splits > 1 {
            let mut r: Vec<u32> = Vec::with_capacity(12);
            r.push(p[4]);
            r.push(p[5]);
            push_addr(&mut r, self.baddr(out));
            r.push(p[6]);
            r.push(p[7]);
            r.push(m as u32);
            r.push(n as u32);
            r.push(splits as u32);
            r.push(flags);
            r.push(n as u32);
            r.push(accumulate.to_bits());
            self.dispatch(K_GEMM_REDUCE, &r, ceil_div(m * n, 256), 1, 1);
        }
    }

    fn layer_norm(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, gamma: &Weight, beta: &Weight, eps: f32) {
        assert!(voxasr_core::extents::fits(x.len, rows, cols) && voxasr_core::extents::fits(out.len, rows, cols));
        assert!(gamma.rows * gamma.cols >= cols && beta.rows * beta.cols >= cols);
        let mut p: Vec<u32> = Vec::with_capacity(11);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(gamma));
        push_addr(&mut p, self.waddr(beta));
        p.push(rows as u32);
        p.push(cols as u32);
        p.push(eps.to_bits());
        self.dispatch(K_LAYERNORM, &p, rows as u32, 1, 1);
    }

    fn glu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        assert!(voxasr_core::extents::fits(x.len, rows, 2 * cols) && voxasr_core::extents::fits(out.len, rows, cols));
        let mut p: Vec<u32> = Vec::with_capacity(6);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(rows as u32);
        p.push(cols as u32);
        self.dispatch(K_GLU, &p, ceil_div(rows * cols, 256), 1, 1);
    }

    fn dwconv1d_bn_silu(&mut self, x: Buf, out: Buf, t: usize, c: usize, w: &Weight, scale: &Weight, shift: &Weight) {
        assert!(voxasr_core::extents::fits(x.len, t, c) && voxasr_core::extents::fits(out.len, t, c));
        assert!(w.rows == c && scale.rows * scale.cols >= c && shift.rows * shift.cols >= c);
        let mut p: Vec<u32> = Vec::with_capacity(13);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, self.waddr(scale));
        push_addr(&mut p, self.waddr(shift));
        p.push(t as u32);
        p.push(c as u32);
        p.push(w.cols as u32);
        self.dispatch(K_DWCONV1D, &p, ceil_div(t * c, 256), 1, 1);
    }

    fn rel_attention(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize) {
        assert!(t <= ATT_MAX_T, "clip too long for the Vulkan attention kernel");
        assert!(dk <= 256 && t > 0);
        let d = heads * dk;
        assert!(voxasr_core::extents::fits(qkv.len, t, 3 * d) && voxasr_core::extents::fits(pos.len, 2 * t - 1, d) && voxasr_core::extents::fits(out.len, t, d));
        assert!(u.rows * u.cols >= d && v.rows * v.cols >= d);
        let mut p: Vec<u32> = Vec::with_capacity(13);
        push_addr(&mut p, self.baddr(qkv));
        push_addr(&mut p, self.baddr(pos));
        push_addr(&mut p, self.waddr(u));
        push_addr(&mut p, self.waddr(v));
        push_addr(&mut p, self.baddr(out));
        p.push(t as u32);
        p.push(heads as u32);
        p.push(dk as u32);
        if dk == 128 && t >= FLASH_T {
            self.dispatch(K_ATTENTION_FLASH, &p, ceil_div(t, 8), heads as u32, 1);
        } else {
            let kernel = if t <= ATT_SHORT_T { K_ATTENTION } else { K_ATTENTION_LONG };
            self.dispatch(kernel, &p, t as u32, heads as u32, 1);
        }
    }

    fn conv2d_s2_relu(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight) {
        let c = w.rows;
        assert!(w.cols == 9 && bias.cols >= c);
        assert!(voxasr_core::extents::fits(x.len, t_in, f_in) && voxasr_core::extents::fits(out.len, s2_len(t_in), s2_len(f_in) * c));
        let mut p: Vec<u32> = Vec::with_capacity(11);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, self.waddr(bias));
        p.push(t_in as u32);
        p.push(f_in as u32);
        p.push(c as u32);
        self.dispatch(K_CONV2D, &p, ceil_div(s2_len(t_in) * s2_len(f_in) * c, 256), 1, 1);
    }

    fn dwconv2d_s2(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, w: &Weight, bias: &Weight) {
        assert!(w.rows == c && w.cols == 9 && bias.cols >= c);
        assert!(voxasr_core::extents::fits(x.len, t_in, f_in * c) && voxasr_core::extents::fits(out.len, s2_len(t_in), s2_len(f_in) * c));
        let mut p: Vec<u32> = Vec::with_capacity(11);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, self.waddr(bias));
        p.push(t_in as u32);
        p.push(f_in as u32);
        p.push(c as u32);
        self.dispatch(K_DWCONV2D, &p, ceil_div(s2_len(t_in) * s2_len(f_in) * c, 256), 1, 1);
    }

    fn flush(&mut self) {
        if self.recording {
            let ns = vkffi::submit(self.h);
            self.recording = false;
            if ns < 0 {
                self.fail("submit");
            }
            self.gpu_ns += ns;
        }
    }

    fn take_profile(&mut self) -> String {
        let mut s = format!("  gpu {:.2} ms over {} dispatches\n", (self.gpu_ns as f64) / 1e6, self.dispatches);
        let mut kt = vec![0u64; 64];
        if vkffi::kernel_times(self.h, &mut kt) == 0 {
            let names = ["gemm_f16", "gemm_f32", "layernorm", "glu", "dwconv1d", "attention", "conv2d_s2", "dwconv2d_s2", "gemm_reduce", "attention_l", "gemv_f16", "dec_step", "argmax", "gemm_small16", "gemm_small32", "gemm_small64", "attention_flash", "gemm_big4", "gemm_big8"];
            let mut k = 0;
            while k < names.len() {
                if kt[2 * k + 1] > 0 {
                    s.push_str(&format!("    {:<12} {:>8.2} ms {:>6} calls\n", names[k], (kt[2 * k] as f64) / 1e6, kt[2 * k + 1]));
                }
                k += 1;
            }
        }
        self.gpu_ns = 0;
        self.dispatches = 0;
        s
    }
}

impl Drop for VkOps {
    fn drop(&mut self) {
        vkffi::close(self.h);
    }
}
