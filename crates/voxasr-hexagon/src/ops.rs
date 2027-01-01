//! Hexagon cDSP [`WeightSink`] and [`Ops`] backend.
//!
//! - [`HexagonLoader`] packs model weights into 128-byte-aligned persistent
//!   FastRPC / DMA-BUF chunks (`Q8_0` and `Q6_K` repacked for contiguous HVX
//!   `vrmpy` dot products; `F32`, `F16`, `Q4_K`, `Q5_K` kept in native layout).
//! - [`HexagonOps`] batches hot ASR ops (`matmul` across all 6 dtypes,
//!   `layer_norm`, `rms_norm`, `glu`, `swiglu`, `rope`, `rope_interleaved`,
//!   `dwconv1d`, `dwconv1d_bn_silu`, `activate`, `add`, `add_to`, `scale_add`,
//!   `mul`) into FastRPC command packets executed on Hexagon HVX, while
//!   running structural and attention ops directly on the CPU-mapped shared
//!   slabs using `voxasr_core`'s SIMD `KernelSet` + `Parallel` pool so every
//!   model architecture works end-to-end without panics or extra buffer copies.

use crate::abi::{self, HtpOp};
use crate::ctx::{HexagonBuffer, HexagonContext};
use crate::fastrpc::InvokeBuf;
use std::cell::RefCell;
use std::sync::Arc;
use std::time::Instant;
use voxasr_core::cpu::{
    attention_blocks, mha_row, rel_attention_blocks_keys, rel_attention_rows_keys, Keys,
};
use voxasr_core::kernels::{self, KernelSet, PANEL};
use voxasr_core::kquant;
use voxasr_core::ops::{
    causal_s2_len, conv_len, s2_len, Act, ArenaId, Buf, DType, EngineError, Ops, Weight, WeightSink,
};
use voxasr_core::par::{rows_mut, Parallel, Slots};

/// Persistent weight chunk size (64 MiB), keeping the number of FastRPC
/// RO buffer descriptors low while respecting the 32-bit IOVA ceiling.
const WEIGHT_CHUNK_BYTES: usize = 64 << 20;

/// Activation slab size (16 MiB) per arena bump allocator.
const ACT_SLAB_BYTES: usize = 16 << 20;

/// Maximum total FastRPC arguments (`in + out`) per batch invocation.
/// Linux `drivers/misc/fastrpc.c` enforces `FASTRPC_MAX_FDLIST = 16`; staying
/// at `<= 14` leaves headroom for internal shell metadata.
const MAX_FASTRPC_ARGS: usize = 14;

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

#[inline]
fn act_to_htp(act: Act) -> u16 {
    match act {
        Act::None => abi::ACT_NONE,
        Act::Relu => abi::ACT_RELU,
        Act::Silu => abi::ACT_SILU,
        Act::Sigmoid => abi::ACT_SIGMOID,
        Act::Gelu => abi::ACT_GELU,
    }
}

/// Metadata for one resident weight stored in [`HexagonWeights`].
#[derive(Clone, Copy, Debug)]
struct WeightDesc {
    chunk: usize,
    byte_off: u32,
    /// Relative byte offset from `byte_off` to the scale table for repacked Q8_0 / Q6_K.
    scale_off: u32,
    rows: usize,
    cols: usize,
    dtype: DType,
    byte_len: usize,
}

/// Immutable model weights resident in persistent FastRPC / DMA-BUF chunks,
/// shared across sessions on one model.
pub struct HexagonWeights {
    ctx: Arc<HexagonContext>,
    chunks: Vec<HexagonBuffer>,
    descs: Vec<WeightDesc>,
    total_bytes: usize,
}

impl HexagonWeights {
    pub fn bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn context(&self) -> &Arc<HexagonContext> {
        &self.ctx
    }

    fn desc(&self, w: &Weight) -> &WeightDesc {
        &self.descs[w.id as usize]
    }

    /// Zero-copy f32 view of a resident `F32` weight (used by CPU-fallback ops).
    fn f32_slice(&self, w: &Weight) -> &[f32] {
        let d = self.desc(w);
        debug_assert_eq!(d.dtype, DType::F32);
        let count = d.rows * d.cols;
        self.chunks[d.chunk].as_f32_slice(d.byte_off as usize, count)
    }
}

/// Builds [`HexagonWeights`] by streaming tensors into persistent DMA-BUF chunks.
pub struct HexagonLoader {
    ctx: Arc<HexagonContext>,
    chunks: Vec<HexagonBuffer>,
    used: usize,
    descs: Vec<WeightDesc>,
    total_bytes: usize,
}

impl HexagonLoader {
    pub fn new(ctx: Arc<HexagonContext>) -> Self {
        Self {
            ctx,
            chunks: Vec::new(),
            used: 0,
            descs: Vec::new(),
            total_bytes: 0,
        }
    }

    pub fn finish(self) -> Result<Arc<HexagonWeights>, EngineError> {
        if self.ctx.is_lost() {
            return Err(EngineError::DeviceLost);
        }
        Ok(Arc::new(HexagonWeights {
            ctx: self.ctx,
            chunks: self.chunks,
            descs: self.descs,
            total_bytes: self.total_bytes,
        }))
    }

    fn alloc_space(&mut self, bytes: usize) -> Result<(usize, u32), EngineError> {
        let need = bytes.max(abi::HVX_ALIGN);
        let at = align_up(self.used, abi::HVX_ALIGN);
        let fits = self
            .chunks
            .last()
            .is_some_and(|c| at.checked_add(need).is_some_and(|end| end <= c.len()));
        if !fits {
            let chunk_len = WEIGHT_CHUNK_BYTES.max(align_up(need, 4096));
            let buf = self.ctx.alloc_buffer(chunk_len, true)?;
            self.chunks.push(buf);
            self.used = need;
            let idx = self.chunks.len() - 1;
            return Ok((idx, 0));
        }
        let off = u32::try_from(at).map_err(|_| {
            EngineError::Failed(String::from("Hexagon weight chunk offset overflow"))
        })?;
        self.used = at + need;
        Ok((self.chunks.len() - 1, off))
    }

    fn push_desc(&mut self, desc: WeightDesc) -> Weight {
        let id = self.descs.len() as u32;
        self.total_bytes += desc.byte_len;
        let w = Weight {
            id,
            rows: desc.rows,
            cols: desc.cols,
            dtype: desc.dtype,
        };
        self.descs.push(desc);
        w
    }
}

fn concat_parts(parts: &[&[u8]], dst: &mut [u8]) {
    let mut off = 0;
    for p in parts {
        dst[off..off + p.len()].copy_from_slice(p);
        off += p.len();
    }
}

impl WeightSink for HexagonLoader {
    fn weight_f16(
        &mut self,
        parts: &[&[u8]],
        rows: usize,
        cols: usize,
    ) -> Result<Weight, EngineError> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let expected = rows
            .checked_mul(cols)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| EngineError::Failed(String::from("weight_f16: shape overflow")))?;
        if total != expected {
            return Err(EngineError::Failed(String::from(
                "weight_f16: size mismatch",
            )));
        }
        let (chunk, byte_off) = self.alloc_space(total)?;
        if total > 0 {
            let off = byte_off as usize;
            concat_parts(
                parts,
                &mut self.chunks[chunk].as_mut_slice()[off..off + total],
            );
        }
        Ok(self.push_desc(WeightDesc {
            chunk,
            byte_off,
            scale_off: 0,
            rows,
            cols,
            dtype: DType::F16,
            byte_len: total,
        }))
    }

    fn weight_f32(
        &mut self,
        data: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Weight, EngineError> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| EngineError::Failed(String::from("weight_f32: shape overflow")))?;
        if data.len() != expected {
            return Err(EngineError::Failed(String::from(
                "weight_f32: size mismatch",
            )));
        }
        let total = data.len() * 4;
        let (chunk, byte_off) = self.alloc_space(total)?;
        if total > 0 {
            let dst = self.chunks[chunk].as_f32_slice_mut(byte_off as usize, data.len());
            dst.copy_from_slice(data);
        }
        Ok(self.push_desc(WeightDesc {
            chunk,
            byte_off,
            scale_off: 0,
            rows,
            cols,
            dtype: DType::F32,
            byte_len: total,
        }))
    }

    fn weight_q8_0(
        &mut self,
        parts: &[&[u8]],
        rows: usize,
        cols: usize,
    ) -> Result<Weight, EngineError> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        if cols % 32 != 0 || total != rows * (cols / 32) * 34 {
            return Err(EngineError::Failed(String::from(
                "weight_q8_0: size mismatch",
            )));
        }
        let nb_row = cols / 32;
        let q_bytes = rows * cols;
        let scale_off = align_up(q_bytes, abi::HVX_ALIGN);
        let d_bytes = rows * nb_row * 2;
        let packed_len = scale_off + d_bytes;
        let scale_off_u32 = u32::try_from(scale_off)
            .map_err(|_| EngineError::Failed(String::from("weight_q8_0: tensor exceeds 4 GiB")))?;

        let mut raw = vec![0u8; total];
        concat_parts(parts, &mut raw);

        let (chunk, byte_off) = self.alloc_space(packed_len)?;
        let dst = &mut self.chunks[chunk].as_mut_slice()
            [byte_off as usize..byte_off as usize + packed_len];
        let (wq, rest) = dst.split_at_mut(scale_off);
        let wd = &mut rest[..d_bytes];

        for (blk_idx, blk) in raw.as_chunks::<34>().0.iter().enumerate() {
            wd[blk_idx * 2] = blk[0];
            wd[blk_idx * 2 + 1] = blk[1];
            wq[blk_idx * 32..(blk_idx + 1) * 32].copy_from_slice(&blk[2..34]);
        }

        Ok(self.push_desc(WeightDesc {
            chunk,
            byte_off,
            scale_off: scale_off_u32,
            rows,
            cols,
            dtype: DType::Q8_0,
            byte_len: packed_len,
        }))
    }

    fn weight_kquant(
        &mut self,
        parts: &[&[u8]],
        rows: usize,
        cols: usize,
        dtype: DType,
    ) -> Result<Weight, EngineError> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let bs = match dtype {
            DType::Q4K => kquant::Q4K_BLOCK,
            DType::Q5K => kquant::Q5K_BLOCK,
            DType::Q6K => kquant::Q6K_BLOCK,
            _ => {
                return Err(EngineError::Failed(String::from(
                    "weight_kquant: not a K-quant",
                )))
            }
        };
        if !cols.is_multiple_of(kquant::QK_K) || total != rows * (cols / kquant::QK_K) * bs {
            return Err(EngineError::Failed(String::from(
                "weight_kquant: size mismatch",
            )));
        }

        match dtype {
            DType::Q4K | DType::Q5K => {
                let (chunk, byte_off) = self.alloc_space(total)?;
                if total > 0 {
                    let off = byte_off as usize;
                    concat_parts(
                        parts,
                        &mut self.chunks[chunk].as_mut_slice()[off..off + total],
                    );
                }
                Ok(self.push_desc(WeightDesc {
                    chunk,
                    byte_off,
                    scale_off: 0,
                    rows,
                    cols,
                    dtype,
                    byte_len: total,
                }))
            }
            DType::Q6K => {
                let nsc_total = rows * (cols / 16);
                let q_bytes = rows * cols;
                let scale_off = align_up(q_bytes, abi::HVX_ALIGN);
                let sc_bytes = nsc_total * 4;
                let packed_len = scale_off + sc_bytes;
                let scale_off_u32 = u32::try_from(scale_off).map_err(|_| {
                    EngineError::Failed(String::from("weight_q6k: tensor exceeds 4 GiB"))
                })?;

                let mut raw = vec![0u8; total];
                concat_parts(parts, &mut raw);

                let (chunk, byte_off) = self.alloc_space(packed_len)?;
                let dst = &mut self.chunks[chunk].as_mut_slice()
                    [byte_off as usize..byte_off as usize + packed_len];
                let (wq, rest) = dst.split_at_mut(scale_off);
                let wsc = &mut rest[..sc_bytes];

                for (blk_idx, blk) in raw
                    .as_chunks::<{ kquant::Q6K_BLOCK }>()
                    .0
                    .iter()
                    .enumerate()
                {
                    let d = kernels::f16_to_f32((blk[208] as u16) | ((blk[209] as u16) << 8));
                    let q_dst = &mut wq[blk_idx * 256..(blk_idx + 1) * 256];
                    for (i, slot) in q_dst.iter_mut().enumerate() {
                        *slot = (kquant::q6k_raw(blk, i) as i32 - 32) as i8 as u8;
                    }
                    let sc_base = blk_idx * 16;
                    for g in 0..16 {
                        let sc = d * (blk[192 + g] as i8 as f32);
                        let off = (sc_base + g) * 4;
                        wsc[off..off + 4].copy_from_slice(&sc.to_le_bytes());
                    }
                }

                Ok(self.push_desc(WeightDesc {
                    chunk,
                    byte_off,
                    scale_off: scale_off_u32,
                    rows,
                    cols,
                    dtype: DType::Q6K,
                    byte_len: packed_len,
                }))
            }
            _ => unreachable!(),
        }
    }
}

/// Location of a logical activation [`Buf`] inside a session's slab table.
#[derive(Clone, Copy, Debug)]
struct ActBufLoc {
    slab: usize,
    byte_off: usize,
    len_f32: usize,
    alive: bool,
}

#[derive(Default)]
struct ArenaState {
    slabs: Vec<usize>,
    bufs: Vec<u32>,
    last_used: usize,
}

/// Symbolic buffer reference recorded while batching ops prior to `flush()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotRef {
    WeightChunk(usize),
    ActSlab(usize),
}

struct QueuedOp {
    op: HtpOp,
    refs: [Option<SlotRef>; 5], // a, b, c, d, out
}

thread_local! {
    static FALLBACK_SCRATCH: RefCell<[Vec<f32>; 2]> = const { RefCell::new([Vec::new(), Vec::new()]) };
}

/// Telemetry counters recorded by a [`HexagonOps`] session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HexagonSessionStats {
    pub dsp_batches: u64,
    pub dsp_ops: u64,
    pub cpu_fallback_ops: u64,
}

/// One execution session on a Hexagon cDSP model.
pub struct HexagonOps {
    ctx: Arc<HexagonContext>,
    weights: Arc<HexagonWeights>,
    ks: &'static KernelSet,
    par: Arc<dyn Parallel>,

    // Activation slabs and arena bookkeeping.
    slabs: Vec<Option<HexagonBuffer>>,
    bufs: Vec<ActBufLoc>,
    arenas: Vec<ArenaState>,

    // Pre-allocated command and response FastRPC buffers.
    cmd_buf: HexagonBuffer,
    rsp_buf: HexagonBuffer,

    // Pending HVX batch state.
    pending_ro: Vec<usize>,
    pending_rw: Vec<usize>,
    pending_ops: Vec<QueuedOp>,
    last_err: Option<EngineError>,

    // CPU-fallback attention packing scratch.
    attn: Vec<f32>,

    // Telemetry and optional profiling (`VOXASR_PROFILE=1`).
    stats: HexagonSessionStats,
    profile: bool,
    dsp_ms: f64,
    cpu_ms: f64,
}

impl HexagonOps {
    pub fn new(
        weights: Arc<HexagonWeights>,
        ks: &'static KernelSet,
        par: Arc<dyn Parallel>,
    ) -> Result<Self, EngineError> {
        let ctx = Arc::clone(&weights.ctx);
        let max_cmd = std::mem::size_of::<abi::HtpBatchHeader>()
            + abi::MAX_BATCH_OPS * std::mem::size_of::<HtpOp>();
        let cmd_buf = ctx.alloc_buffer(max_cmd, false)?;
        let rsp_buf = ctx.alloc_buffer(std::mem::size_of::<abi::HtpBatchRsp>(), false)?;
        Ok(Self {
            ctx,
            weights,
            ks,
            par,
            slabs: Vec::new(),
            bufs: Vec::new(),
            arenas: Vec::new(),
            cmd_buf,
            rsp_buf,
            pending_ro: Vec::new(),
            pending_rw: Vec::new(),
            pending_ops: Vec::new(),
            last_err: None,
            attn: Vec::new(),
            stats: HexagonSessionStats::default(),
            profile: std::env::var("VOXASR_PROFILE")
                .map(|v| v == "1")
                .unwrap_or(false),
            dsp_ms: 0.0,
            cpu_ms: 0.0,
        })
    }

    pub fn stats(&self) -> HexagonSessionStats {
        self.stats
    }

    pub fn context(&self) -> &Arc<HexagonContext> {
        &self.ctx
    }

    fn buf_loc(&self, b: Buf) -> Result<(usize, usize, usize), EngineError> {
        let loc = self
            .bufs
            .get(b.id as usize)
            .copied()
            .filter(|l| l.alive)
            .ok_or_else(|| {
                EngineError::Failed(format!("HexagonOps: invalid or freed buffer {}", b.id))
            })?;
        if b.off + b.len > loc.len_f32 {
            return Err(EngineError::Failed(String::from(
                "HexagonOps: buffer view out of bounds",
            )));
        }
        Ok((loc.slab, loc.byte_off + b.off * 4, loc.len_f32 - b.off))
    }

    fn slab_slice_f32(&self, slab: usize, byte_off: usize, count: usize) -> &[f32] {
        let buf = self.slabs[slab].as_ref().expect("alive slab");
        buf.as_f32_slice(byte_off, count)
    }

    fn slab_slice_f32_mut(&mut self, slab: usize, byte_off: usize, count: usize) -> &mut [f32] {
        let buf = self.slabs[slab].as_mut().expect("alive slab");
        buf.as_f32_slice_mut(byte_off, count)
    }

    fn record_err(&mut self, err: EngineError) {
        if self.last_err.is_none() {
            self.last_err = Some(err);
        }
    }

    fn flush_before_cpu(&mut self) -> bool {
        if self.last_err.is_some() {
            return false;
        }
        if !self.pending_ops.is_empty() {
            if let Err(e) = self.submit_pending() {
                self.record_err(e);
                return false;
            }
        }
        true
    }

    fn queue_dsp_op(&mut self, op: HtpOp, refs: [Option<SlotRef>; 5]) {
        if self.last_err.is_some() {
            return;
        }
        // Compute incremental RO/RW counts to guarantee we stay within FastRPC fdlist limits.
        let mut add_ro = 0usize;
        let mut add_rw = 0usize;
        let mut seen_ro = [usize::MAX; 5];
        let mut n_seen_ro = 0usize;
        let mut seen_rw = [usize::MAX; 5];
        let mut n_seen_rw = 0usize;

        for r in refs.into_iter().flatten() {
            match r {
                SlotRef::WeightChunk(c) => {
                    if !self.pending_ro.contains(&c) && !seen_ro[..n_seen_ro].contains(&c) {
                        seen_ro[n_seen_ro] = c;
                        n_seen_ro += 1;
                        add_ro += 1;
                    }
                }
                SlotRef::ActSlab(s) => {
                    if !self.pending_rw.contains(&s) && !seen_rw[..n_seen_rw].contains(&s) {
                        seen_rw[n_seen_rw] = s;
                        n_seen_rw += 1;
                        add_rw += 1;
                    }
                }
            }
        }

        let projected_args =
            2 + (self.pending_ro.len() + add_ro) + 2 * (self.pending_rw.len() + add_rw);
        let max_ops = self.ctx.handshake().max_batch_ops;
        if !self.pending_ops.is_empty()
            && (projected_args > MAX_FASTRPC_ARGS || self.pending_ops.len() >= max_ops)
        {
            if let Err(e) = self.submit_pending() {
                self.record_err(e);
                return;
            }
        }

        for r in refs.into_iter().flatten() {
            match r {
                SlotRef::WeightChunk(c) => {
                    if !self.pending_ro.contains(&c) {
                        self.pending_ro.push(c);
                    }
                }
                SlotRef::ActSlab(s) => {
                    if !self.pending_rw.contains(&s) {
                        self.pending_rw.push(s);
                    }
                }
            }
        }
        self.pending_ops.push(QueuedOp { op, refs });
    }

    fn submit_pending(&mut self) -> Result<(), EngineError> {
        if self.pending_ops.is_empty() {
            return Ok(());
        }
        let n_ro = self.pending_ro.len();
        let ro_bufs: Vec<InvokeBuf> = self
            .pending_ro
            .iter()
            .map(|&idx| self.weights.chunks[idx].as_invoke_buf())
            .collect();
        let rw_bufs: Vec<InvokeBuf> = self
            .pending_rw
            .iter()
            .map(|&idx| {
                self.slabs[idx]
                    .as_ref()
                    .expect("active slab")
                    .as_invoke_buf()
            })
            .collect();

        let resolve = |r: Option<SlotRef>, ro: &[usize], rw: &[usize]| -> u16 {
            match r {
                None => abi::SLOT_NONE,
                Some(SlotRef::WeightChunk(c)) => {
                    ro.iter().position(|&x| x == c).expect("ro slot") as u16
                }
                Some(SlotRef::ActSlab(s)) => {
                    (n_ro + rw.iter().position(|&x| x == s).expect("rw slot")) as u16
                }
            }
        };

        let mut wire_ops = Vec::with_capacity(self.pending_ops.len());
        for q in &self.pending_ops {
            let mut op = q.op;
            op.slot_a = resolve(q.refs[0], &self.pending_ro, &self.pending_rw);
            op.slot_b = resolve(q.refs[1], &self.pending_ro, &self.pending_rw);
            op.slot_c = resolve(q.refs[2], &self.pending_ro, &self.pending_rw);
            op.slot_d = resolve(q.refs[3], &self.pending_ro, &self.pending_rw);
            op.slot_out = resolve(q.refs[4], &self.pending_ro, &self.pending_rw);
            wire_ops.push(op);
        }

        self.pending_ops.clear();
        self.pending_ro.clear();
        self.pending_rw.clear();

        let t0 = self.profile.then(Instant::now);
        let rsp = self.ctx.exec_batch(
            &mut self.cmd_buf,
            &mut self.rsp_buf,
            &wire_ops,
            &ro_bufs,
            &rw_bufs,
        )?;
        if let Some(t) = t0 {
            self.dsp_ms += t.elapsed().as_secs_f64() * 1000.0;
        }
        self.stats.dsp_batches += 1;
        self.stats.dsp_ops += rsp.ops_executed as u64;
        Ok(())
    }

    fn parts(&self, rows: usize, work: usize) -> usize {
        let by_work = work / 16384 + 1;
        self.par.threads().min(rows).min(by_work).max(1)
    }

    fn note_cpu_fallback(&mut self, t0: Option<Instant>) {
        self.stats.cpu_fallback_ops += 1;
        if let Some(t) = t0 {
            self.cpu_ms += t.elapsed().as_secs_f64() * 1000.0;
        }
    }

    /// Borrow an immutable input slice and a mutable output slice from the slab
    /// pool simultaneously when `in_buf` and `out_buf` are non-overlapping.
    ///
    /// Safety: Caller verifies `in_buf` and `out_buf` do not overlap in memory
    /// (different `Buf.id`, since distinct allocations inside the same slab occupy
    /// disjoint byte ranges).
    fn io_slices(
        &mut self,
        x: Buf,
        x_len: usize,
        out: Buf,
        out_len: usize,
    ) -> Result<(&[f32], &mut [f32]), EngineError> {
        let (xs, xo, x_avail) = self.buf_loc(x)?;
        let (os, oo, o_avail) = self.buf_loc(out)?;
        if x_avail < x_len || o_avail < out_len {
            return Err(EngineError::Failed(String::from(
                "HexagonOps: CPU fallback slice bounds",
            )));
        }
        if xs == os {
            let x_end = xo + x_len * 4;
            let o_end = oo + out_len * 4;
            if xo < o_end && oo < x_end {
                return Err(EngineError::Failed(String::from(
                    "HexagonOps: overlapping input and output slices",
                )));
            }
            let base = self.slabs[xs].as_mut().expect("alive slab").as_mut_ptr();
            let x_slice = unsafe { std::slice::from_raw_parts(base.add(xo) as *const f32, x_len) };
            let o_slice =
                unsafe { std::slice::from_raw_parts_mut(base.add(oo) as *mut f32, out_len) };
            Ok((x_slice, o_slice))
        } else {
            let x_ptr = self.slabs[xs].as_ref().expect("alive slab").as_ptr();
            let o_ptr = self.slabs[os].as_mut().expect("alive slab").as_mut_ptr();
            let x_slice = unsafe { std::slice::from_raw_parts(x_ptr.add(xo) as *const f32, x_len) };
            let o_slice =
                unsafe { std::slice::from_raw_parts_mut(o_ptr.add(oo) as *mut f32, out_len) };
            Ok((x_slice, o_slice))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d_s2_lead(
        &mut self,
        x: Buf,
        out: Buf,
        t_in: usize,
        f_in: usize,
        w: &Weight,
        bias: &Weight,
        lead: usize,
        act: Act,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        let c = w.rows;
        let t_out = if lead == 1 {
            s2_len(t_in)
        } else {
            causal_s2_len(t_in)
        };
        let f_out = if lead == 1 {
            s2_len(f_in)
        } else {
            causal_s2_len(f_in)
        };
        let weights = Arc::clone(&self.weights);
        let (ws, bs) = (weights.f32_slice(w), weights.f32_slice(bias));
        let mut wt = vec![0.0f32; 9 * c];
        for ch in 0..c {
            for q in 0..9 {
                wt[q * c + ch] = ws[ch * 9 + q];
            }
        }
        let ks = self.ks;
        let par = Arc::clone(&self.par);
        let parts = self.parts(t_out, t_out * f_out * c * 9);
        let Ok((xs, os)) = self.io_slices(x, t_in * f_in, out, t_out * f_out * c) else {
            self.record_err(EngineError::Failed(String::from(
                "conv2d_s2: invalid buffer",
            )));
            return;
        };
        let wtr = &wt;
        rows_mut(
            par.as_ref(),
            os,
            f_out * c,
            t_out,
            parts,
            &|first, chunk| {
                let rows = chunk.len() / (f_out * c);
                for r in 0..rows {
                    let to = first + r;
                    for fo in 0..f_out {
                        let base = (r * f_out + fo) * c;
                        let dst = &mut chunk[base..base + c];
                        dst.copy_from_slice(&bs[..c]);
                        for kh in 0..3 {
                            let ti = 2 * to + kh;
                            if ti < lead || ti - lead >= t_in {
                                continue;
                            }
                            for kx in 0..3 {
                                let fi = 2 * fo + kx;
                                if fi < lead || fi - lead >= f_in {
                                    continue;
                                }
                                let xv = xs[(ti - lead) * f_in + fi - lead];
                                let wb = &wtr[(kh * 3 + kx) * c..(kh * 3 + kx + 1) * c];
                                (ks.axpy)(xv, wb, dst);
                            }
                        }
                        match act {
                            Act::Silu => {
                                for v in dst.iter_mut() {
                                    *v = kernels::silu(*v);
                                }
                            }
                            _ => {
                                for v in dst.iter_mut() {
                                    if *v < 0.0 {
                                        *v = 0.0;
                                    }
                                }
                            }
                        }
                    }
                }
            },
        );
        self.note_cpu_fallback(t0);
    }

    #[allow(clippy::too_many_arguments)]
    fn dwconv2d_s2_lead(
        &mut self,
        x: Buf,
        out: Buf,
        t_in: usize,
        f_in: usize,
        c: usize,
        w: &Weight,
        bias: &Weight,
        lead: usize,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        let t_out = if lead == 1 {
            s2_len(t_in)
        } else {
            causal_s2_len(t_in)
        };
        let f_out = if lead == 1 {
            s2_len(f_in)
        } else {
            causal_s2_len(f_in)
        };
        let weights = Arc::clone(&self.weights);
        let (ws, bs) = (weights.f32_slice(w), weights.f32_slice(bias));
        let mut wt = vec![0.0f32; 9 * c];
        for ch in 0..c {
            for q in 0..9 {
                wt[q * c + ch] = ws[ch * 9 + q];
            }
        }
        let ks = self.ks;
        let par = Arc::clone(&self.par);
        let parts = self.parts(t_out, t_out * f_out * c * 9);
        let Ok((xs, os)) = self.io_slices(x, t_in * f_in * c, out, t_out * f_out * c) else {
            self.record_err(EngineError::Failed(String::from(
                "dwconv2d_s2: invalid buffer",
            )));
            return;
        };
        let wtr = &wt;
        rows_mut(
            par.as_ref(),
            os,
            f_out * c,
            t_out,
            parts,
            &|first, chunk| {
                let rows = chunk.len() / (f_out * c);
                for r in 0..rows {
                    let to = first + r;
                    for fo in 0..f_out {
                        let base = (r * f_out + fo) * c;
                        let dst = &mut chunk[base..base + c];
                        dst.copy_from_slice(&bs[..c]);
                        for kh in 0..3 {
                            let ti = 2 * to + kh;
                            if ti < lead || ti - lead >= t_in {
                                continue;
                            }
                            for kx in 0..3 {
                                let fi = 2 * fo + kx;
                                if fi < lead || fi - lead >= f_in {
                                    continue;
                                }
                                let src = ((ti - lead) * f_in + fi - lead) * c;
                                (ks.mul_acc)(
                                    &wtr[(kh * 3 + kx) * c..(kh * 3 + kx + 1) * c],
                                    &xs[src..src + c],
                                    dst,
                                );
                            }
                        }
                    }
                }
            },
        );
        self.note_cpu_fallback(t0);
    }

    #[allow(clippy::too_many_arguments)]
    fn rel_attention_keys(
        &mut self,
        qkv: Buf,
        pos: Buf,
        u: &Weight,
        v: &Weight,
        out: Buf,
        t: usize,
        heads: usize,
        dk: usize,
        keys: Keys,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        let d = heads * dk;
        let weights = Arc::clone(&self.weights);
        let (uu, vv) = (weights.f32_slice(u), weights.f32_slice(v));
        let ks = self.ks;
        let par = Arc::clone(&self.par);
        let parts = self.parts(t, t * t * d);

        let Ok((qs, qo, _)) = self.buf_loc(qkv) else {
            self.record_err(EngineError::Failed(String::from("rel_attention: bad qkv")));
            return;
        };
        let Ok((ps, po, _)) = self.buf_loc(pos) else {
            self.record_err(EngineError::Failed(String::from("rel_attention: bad pos")));
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            self.record_err(EngineError::Failed(String::from("rel_attention: bad out")));
            return;
        };

        let q_ptr = self.slabs[qs].as_ref().expect("alive").as_ptr();
        let p_ptr = self.slabs[ps].as_ref().expect("alive").as_ptr();
        let o_ptr = self.slabs[os].as_mut().expect("alive").as_mut_ptr();
        let q = unsafe { std::slice::from_raw_parts(q_ptr.add(qo) as *const f32, t * 3 * d) };
        let p = unsafe { std::slice::from_raw_parts(p_ptr.add(po) as *const f32, (2 * t - 1) * d) };
        let o = unsafe { std::slice::from_raw_parts_mut(o_ptr.add(oo) as *mut f32, t * d) };

        if !dk.is_multiple_of(PANEL * ks.block_panels) {
            rows_mut(par.as_ref(), o, d, t, parts, &|first, chunk| {
                let rows = chunk.len() / d;
                rel_attention_rows_keys(ks, q, p, uu, vv, t, heads, dk, keys, first, rows, chunk);
            });
        } else {
            let mut attn = std::mem::take(&mut self.attn);
            rel_attention_blocks_keys(
                ks,
                par.as_ref(),
                &mut attn,
                q,
                p,
                uu,
                vv,
                t,
                heads,
                dk,
                keys,
                o,
            );
            self.attn = attn;
        }
        self.note_cpu_fallback(t0);
    }
}

impl Ops for HexagonOps {
    fn name(&self) -> String {
        let h = self.ctx.handshake();
        format!(
            "hexagon (v{}, {}x HVX 128B, cpu fallback {})",
            h.dsp_arch, h.hvx_units, self.ks.name
        )
    }

    fn arena_create(&mut self) -> ArenaId {
        self.arenas.push(ArenaState::default());
        (self.arenas.len() - 1) as ArenaId
    }

    fn buffer(&mut self, arena: ArenaId, len: usize) -> Result<Buf, EngineError> {
        let a_idx = arena as usize;
        if a_idx >= self.arenas.len() {
            return Err(EngineError::Failed(String::from(
                "HexagonOps::buffer: no such arena",
            )));
        }
        let bytes = len.checked_mul(4).ok_or_else(|| {
            EngineError::Failed(String::from("HexagonOps::buffer: size overflow"))
        })?;
        let need = align_up(bytes.max(4), abi::HVX_ALIGN);

        let (slab_idx, byte_off) = {
            let a = &mut self.arenas[a_idx];
            let at = align_up(a.last_used, abi::HVX_ALIGN);
            let fits = a.slabs.last().is_some_and(|&s_idx| {
                self.slabs[s_idx]
                    .as_ref()
                    .is_some_and(|b| at.checked_add(need).is_some_and(|end| end <= b.len()))
            });
            if fits {
                let s_idx = *a.slabs.last().unwrap();
                a.last_used = at + need;
                (s_idx, at)
            } else {
                let slab_len = ACT_SLAB_BYTES.max(align_up(need, 4096));
                let slab = self.ctx.alloc_buffer(slab_len, false)?;
                let s_idx = self.slabs.len();
                self.slabs.push(Some(slab));
                a.slabs.push(s_idx);
                a.last_used = need;
                (s_idx, 0)
            }
        };

        let id = self.bufs.len() as u32;
        self.bufs.push(ActBufLoc {
            slab: slab_idx,
            byte_off,
            len_f32: len,
            alive: true,
        });
        self.arenas[a_idx].bufs.push(id);
        Ok(Buf { id, len, off: 0 })
    }

    fn arena_free(&mut self, arena: ArenaId) {
        if !self.pending_ops.is_empty() {
            if let Err(e) = self.submit_pending() {
                self.record_err(e);
            }
        }
        if let Some(a) = self.arenas.get_mut(arena as usize) {
            for id in a.bufs.drain(..) {
                if let Some(loc) = self.bufs.get_mut(id as usize) {
                    loc.alive = false;
                }
            }
            for s_idx in a.slabs.drain(..) {
                self.slabs[s_idx] = None;
            }
            a.last_used = 0;
        }
    }

    fn write(&mut self, b: Buf, data: &[f32]) -> Result<(), EngineError> {
        self.flush()?;
        let (slab, byte_off, avail) = self.buf_loc(b)?;
        if data.len() > avail {
            return Err(EngineError::Failed(String::from(
                "HexagonOps::write: too long",
            )));
        }
        self.slab_slice_f32_mut(slab, byte_off, data.len())
            .copy_from_slice(data);
        Ok(())
    }

    fn read(&mut self, b: Buf, out: &mut [f32]) -> Result<(), EngineError> {
        self.flush()?;
        let (slab, byte_off, avail) = self.buf_loc(b)?;
        if out.len() > avail {
            return Err(EngineError::Failed(String::from(
                "HexagonOps::read: too long",
            )));
        }
        out.copy_from_slice(self.slab_slice_f32(slab, byte_off, out.len()));
        Ok(())
    }

    fn argmax(&mut self, x: Buf, n: usize) -> Result<usize, EngineError> {
        self.flush()?;
        let (slab, byte_off, avail) = self.buf_loc(x)?;
        if n > avail {
            return Err(EngineError::Failed(String::from(
                "HexagonOps::argmax: too long",
            )));
        }
        Ok(voxasr_core::ops::argmax(
            self.slab_slice_f32(slab, byte_off, n),
        ))
    }

    fn copy(&mut self, src: Buf, dst: Buf, n: usize) -> Result<(), EngineError> {
        self.flush()?;
        if src.len < n || dst.len < n {
            return Err(EngineError::Failed(String::from(
                "HexagonOps::copy: too long",
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let (ss, so, _) = self.buf_loc(src)?;
        let (ds, doff, _) = self.buf_loc(dst)?;
        if ss == ds {
            let slab = self.slabs[ss].as_mut().expect("alive slab").as_mut_slice();
            slab.copy_within(so..so + n * 4, doff);
        } else {
            let s_ptr = self.slabs[ss].as_ref().expect("alive slab").as_ptr();
            let d_ptr = self.slabs[ds].as_mut().expect("alive slab").as_mut_ptr();
            unsafe {
                std::ptr::copy_nonoverlapping(s_ptr.add(so), d_ptr.add(doff), n * 4);
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), EngineError> {
        if let Some(e) = self.last_err.take() {
            self.pending_ops.clear();
            self.pending_ro.clear();
            self.pending_rw.clear();
            return Err(e);
        }
        self.submit_pending()
    }

    fn matmul(
        &mut self,
        x: Buf,
        w: &Weight,
        bias: Option<&Weight>,
        out: Buf,
        m: usize,
        act: Act,
        accumulate: f32,
    ) {
        if m == 0 || w.rows == 0 || w.cols == 0 || self.last_err.is_some() {
            return;
        }
        assert!(x.id != out.id, "matmul: in place");
        let n = w.rows;
        let k = w.cols;
        assert!(
            voxasr_core::extents::gemm_fits(x.len, out.len, m, k, n),
            "matmul: buffer too small"
        );

        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            self.record_err(EngineError::Failed(String::from("matmul: invalid x")));
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            self.record_err(EngineError::Failed(String::from("matmul: invalid out")));
            return;
        };
        let wd = *self.weights.desc(w);
        let opcode = match wd.dtype {
            DType::F32 => abi::OP_MATMUL_F32,
            DType::F16 => abi::OP_MATMUL_F16,
            DType::Q8_0 => abi::OP_MATMUL_Q8_0,
            DType::Q4K => abi::OP_MATMUL_Q4_K,
            DType::Q5K => abi::OP_MATMUL_Q5_K,
            DType::Q6K => abi::OP_MATMUL_Q6_K,
        };
        let mut flags = act_to_htp(act);
        let (bias_ref, off_c) = if let Some(b) = bias {
            flags |= abi::MM_HAS_BIAS;
            let bd = *self.weights.desc(b);
            (Some(SlotRef::WeightChunk(bd.chunk)), bd.byte_off)
        } else {
            (None, 0)
        };
        if accumulate != 0.0 {
            flags |= abi::MM_ACCUMULATE;
        }

        let op = HtpOp {
            opcode,
            flags,
            off_a: xo as u32,
            off_b: wd.byte_off,
            off_c,
            off_out: oo as u32,
            dim0: m as u32,
            dim1: n as u32,
            dim2: k as u32,
            dim3: wd.scale_off,
            param0: accumulate.to_bits(),
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                Some(SlotRef::WeightChunk(wd.chunk)),
                bias_ref,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn layer_norm(
        &mut self,
        x: Buf,
        out: Buf,
        rows: usize,
        cols: usize,
        gamma: &Weight,
        beta: &Weight,
        eps: f32,
    ) {
        if rows == 0 || cols == 0 || self.last_err.is_some() {
            return;
        }
        assert!(
            x.id != out.id
                && voxasr_core::extents::fits(x.len, rows, cols)
                && voxasr_core::extents::fits(out.len, rows, cols),
            "layer_norm: shapes"
        );
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            self.record_err(EngineError::Failed(String::from("layer_norm: bad x")));
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            self.record_err(EngineError::Failed(String::from("layer_norm: bad out")));
            return;
        };
        let gd = *self.weights.desc(gamma);
        let bd = *self.weights.desc(beta);
        let op = HtpOp {
            opcode: abi::OP_LAYER_NORM,
            off_a: xo as u32,
            off_b: gd.byte_off,
            off_c: bd.byte_off,
            off_out: oo as u32,
            dim0: rows as u32,
            dim1: cols as u32,
            param0: eps.to_bits(),
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                Some(SlotRef::WeightChunk(gd.chunk)),
                Some(SlotRef::WeightChunk(bd.chunk)),
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn rms_norm(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, gamma: &Weight, eps: f32) {
        if rows == 0 || cols == 0 || self.last_err.is_some() {
            return;
        }
        assert!(
            x.id != out.id
                && voxasr_core::extents::fits(x.len, rows, cols)
                && voxasr_core::extents::fits(out.len, rows, cols),
            "rms_norm: shapes"
        );
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            self.record_err(EngineError::Failed(String::from("rms_norm: bad x")));
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            self.record_err(EngineError::Failed(String::from("rms_norm: bad out")));
            return;
        };
        let gd = *self.weights.desc(gamma);
        let op = HtpOp {
            opcode: abi::OP_RMS_NORM,
            off_a: xo as u32,
            off_b: gd.byte_off,
            off_out: oo as u32,
            dim0: rows as u32,
            dim1: cols as u32,
            param0: eps.to_bits(),
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                Some(SlotRef::WeightChunk(gd.chunk)),
                None,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn glu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        if rows == 0 || cols == 0 || self.last_err.is_some() {
            return;
        }
        assert!(
            x.id != out.id
                && voxasr_core::extents::fits(x.len, rows, 2 * cols)
                && voxasr_core::extents::fits(out.len, rows, cols),
            "glu: shapes"
        );
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            return;
        };
        let op = HtpOp {
            opcode: abi::OP_GLU,
            off_a: xo as u32,
            off_out: oo as u32,
            dim0: rows as u32,
            dim1: cols as u32,
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                None,
                None,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn swiglu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        if rows == 0 || cols == 0 || self.last_err.is_some() {
            return;
        }
        assert!(
            x.id != out.id
                && voxasr_core::extents::fits(x.len, rows, 2 * cols)
                && voxasr_core::extents::fits(out.len, rows, cols),
            "swiglu: shapes"
        );
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            return;
        };
        let op = HtpOp {
            opcode: abi::OP_SWIGLU,
            off_a: xo as u32,
            off_out: oo as u32,
            dim0: rows as u32,
            dim1: cols as u32,
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                None,
                None,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn dwconv1d_bn_silu(
        &mut self,
        x: Buf,
        out: Buf,
        t: usize,
        c: usize,
        w: &Weight,
        scale: &Weight,
        shift: &Weight,
    ) {
        if t == 0 || c == 0 || self.last_err.is_some() {
            return;
        }
        assert!(x.id != out.id);
        let kw = w.cols;
        let left = (kw - 1) / 2;
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            return;
        };
        let wd = *self.weights.desc(w);
        let scd = *self.weights.desc(scale);
        let shd = *self.weights.desc(shift);
        let op = HtpOp {
            opcode: abi::OP_DWCONV1D,
            flags: abi::DW_BN_SILU,
            off_a: xo as u32,
            off_b: wd.byte_off,
            off_c: scd.byte_off,
            off_d: shd.byte_off,
            off_out: oo as u32,
            dim0: t as u32,
            dim1: c as u32,
            dim2: kw as u32,
            dim3: left as u32,
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                Some(SlotRef::WeightChunk(wd.chunk)),
                Some(SlotRef::WeightChunk(scd.chunk)),
                Some(SlotRef::WeightChunk(shd.chunk)),
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn dwconv1d(
        &mut self,
        x: Buf,
        out: Buf,
        t: usize,
        c: usize,
        w: &Weight,
        bias: Option<&Weight>,
        left: usize,
    ) {
        if t == 0 || c == 0 || self.last_err.is_some() {
            return;
        }
        assert!(x.id != out.id);
        let kw = w.cols;
        assert!(left < kw && w.rows == c, "dwconv1d: shapes");
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            return;
        };
        let wd = *self.weights.desc(w);
        let (flags, bias_ref, off_c) = if let Some(b) = bias {
            let bd = *self.weights.desc(b);
            (
                abi::DW_HAS_BIAS,
                Some(SlotRef::WeightChunk(bd.chunk)),
                bd.byte_off,
            )
        } else {
            (0, None, 0)
        };
        let op = HtpOp {
            opcode: abi::OP_DWCONV1D,
            flags,
            off_a: xo as u32,
            off_b: wd.byte_off,
            off_c,
            off_out: oo as u32,
            dim0: t as u32,
            dim1: c as u32,
            dim2: kw as u32,
            dim3: left as u32,
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                Some(SlotRef::WeightChunk(wd.chunk)),
                bias_ref,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn rope(&mut self, x: Buf, out: Buf, rows: usize, heads: usize, dk: usize, table: Buf) {
        if rows == 0 || heads == 0 || dk == 0 || self.last_err.is_some() {
            return;
        }
        assert!(x.id != out.id && dk % 2 == 0);
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            return;
        };
        let Ok((ts, to, _)) = self.buf_loc(table) else {
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            return;
        };
        let op = HtpOp {
            opcode: abi::OP_ROPE,
            off_a: xo as u32,
            off_b: to as u32,
            off_out: oo as u32,
            dim0: rows as u32,
            dim1: heads as u32,
            dim2: dk as u32,
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                Some(SlotRef::ActSlab(ts)),
                None,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn rope_interleaved(
        &mut self,
        x: Buf,
        out: Buf,
        rows: usize,
        heads: usize,
        dk: usize,
        table: Buf,
    ) {
        if rows == 0 || heads == 0 || dk == 0 || self.last_err.is_some() {
            return;
        }
        assert!(dk % 2 == 0, "rope_interleaved: odd dk");
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            return;
        };
        let Ok((ts, to, _)) = self.buf_loc(table) else {
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            return;
        };
        let op = HtpOp {
            opcode: abi::OP_ROPE_INTERLEAVED,
            off_a: xo as u32,
            off_b: to as u32,
            off_out: oo as u32,
            dim0: rows as u32,
            dim1: heads as u32,
            dim2: dk as u32,
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                Some(SlotRef::ActSlab(ts)),
                None,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn activate(&mut self, x: Buf, out: Buf, n: usize, act: Act) {
        if n == 0 || self.last_err.is_some() {
            return;
        }
        assert!(
            x.id != out.id && x.len >= n && out.len >= n,
            "activate: shapes"
        );
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            return;
        };
        let op = HtpOp {
            opcode: abi::OP_ACTIVATE,
            flags: act_to_htp(act),
            off_a: xo as u32,
            off_out: oo as u32,
            dim0: n as u32,
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                None,
                None,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn add(&mut self, x: Buf, out: Buf, n: usize) {
        if n == 0 || self.last_err.is_some() {
            return;
        }
        assert!(x.id != out.id && x.len >= n && out.len >= n, "add: shapes");
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            return;
        };
        let op = HtpOp {
            opcode: abi::OP_ELEMENTWISE,
            flags: abi::ELEM_ADD,
            off_a: xo as u32,
            off_out: oo as u32,
            dim0: n as u32,
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                None,
                None,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn add_to(&mut self, x: Buf, out: Buf, n: usize) {
        self.add(x, out, n);
    }

    fn scale_add(&mut self, x: Buf, y: Buf, out: Buf, n: usize, alpha: f32, beta: f32) {
        if n == 0 || self.last_err.is_some() {
            return;
        }
        assert!(
            x.len >= n && y.len >= n && out.len >= n,
            "scale_add: shapes"
        );
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            return;
        };
        let Ok((ys, yo, _)) = self.buf_loc(y) else {
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            return;
        };
        let op = HtpOp {
            opcode: abi::OP_ELEMENTWISE,
            flags: abi::ELEM_SCALE_ADD,
            off_a: xo as u32,
            off_b: yo as u32,
            off_out: oo as u32,
            dim0: n as u32,
            param0: alpha.to_bits(),
            param1: beta.to_bits(),
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                Some(SlotRef::ActSlab(ys)),
                None,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    fn mul(&mut self, x: Buf, y: Buf, out: Buf, n: usize) {
        if n == 0 || self.last_err.is_some() {
            return;
        }
        assert!(x.len >= n && y.len >= n && out.len >= n, "mul: shapes");
        let Ok((xs, xo, _)) = self.buf_loc(x) else {
            return;
        };
        let Ok((ys, yo, _)) = self.buf_loc(y) else {
            return;
        };
        let Ok((os, oo, _)) = self.buf_loc(out) else {
            return;
        };
        let op = HtpOp {
            opcode: abi::OP_ELEMENTWISE,
            flags: abi::ELEM_MUL,
            off_a: xo as u32,
            off_b: yo as u32,
            off_out: oo as u32,
            dim0: n as u32,
            ..HtpOp::default()
        };
        self.queue_dsp_op(
            op,
            [
                Some(SlotRef::ActSlab(xs)),
                Some(SlotRef::ActSlab(ys)),
                None,
                None,
                Some(SlotRef::ActSlab(os)),
            ],
        );
    }

    // ---- Zero-copy CPU-fallback ops over shared DMA-BUF slabs ----

    fn rel_attention(
        &mut self,
        qkv: Buf,
        pos: Buf,
        u: &Weight,
        v: &Weight,
        out: Buf,
        t: usize,
        heads: usize,
        dk: usize,
        window: usize,
    ) {
        self.rel_attention_keys(qkv, pos, u, v, out, t, heads, dk, Keys::Window(window));
    }

    fn rel_attention_chunked(
        &mut self,
        qkv: Buf,
        pos: Buf,
        u: &Weight,
        v: &Weight,
        out: Buf,
        t: usize,
        heads: usize,
        dk: usize,
        chunk: usize,
        left_chunks: usize,
    ) {
        assert!(chunk > 0, "rel_attention_chunked: chunk 0");
        self.rel_attention_keys(
            qkv,
            pos,
            u,
            v,
            out,
            t,
            heads,
            dk,
            Keys::Chunked(chunk, left_chunks),
        );
    }

    fn attention(
        &mut self,
        qkv: Buf,
        out: Buf,
        t: usize,
        heads: usize,
        dk: usize,
        future: Option<usize>,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        let d = heads * dk;
        let ks = self.ks;
        let par = Arc::clone(&self.par);
        let mut attn = std::mem::take(&mut self.attn);
        let Ok((qs, os)) = self.io_slices(qkv, t * 3 * d, out, t * d) else {
            self.attn = attn;
            self.record_err(EngineError::Failed(String::from(
                "attention: invalid buffer",
            )));
            return;
        };
        attention_blocks(ks, par.as_ref(), &mut attn, qs, t, heads, dk, future, os);
        self.attn = attn;
        self.note_cpu_fallback(t0);
    }

    fn attention_window(
        &mut self,
        qkv: Buf,
        out: Buf,
        t: usize,
        heads: usize,
        dk: usize,
        left: usize,
        right: usize,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        let d = heads * dk;
        assert!(left >= 1, "attention_window: left must be >= 1");
        if t == 0 || d == 0 {
            self.note_cpu_fallback(t0);
            return;
        }
        let stride = 3 * d;
        let r_span = right.max(1);
        let ks = self.ks;
        let par = Arc::clone(&self.par);
        let span = (left + r_span).min(t);
        let parts = self.parts(t, t * heads * span * dk);
        let Ok((qv, os)) = self.io_slices(qkv, t * 3 * d, out, t * d) else {
            self.record_err(EngineError::Failed(String::from(
                "attention_window: invalid buffer",
            )));
            return;
        };
        rows_mut(par.as_ref(), os, d, t, parts, &|first, chunk| {
            for (r, row) in chunk.chunks_mut(d).enumerate() {
                let i = first + r;
                let lo = i.saturating_sub(left - 1);
                let hi = (i + r_span).min(t);
                let len = hi - lo;
                let k_base = &qv[lo * stride + d..];
                let v_base = &qv[lo * stride + 2 * d..];
                for h in 0..heads {
                    let q_h = &qv[i * stride + h * dk..i * stride + (h + 1) * dk];
                    mha_row(
                        ks,
                        q_h,
                        k_base,
                        v_base,
                        stride,
                        h * dk,
                        len,
                        &mut row[h * dk..(h + 1) * dk],
                    );
                }
            }
        });
        self.note_cpu_fallback(t0);
    }

    fn mha(
        &mut self,
        q: Buf,
        q_stride: usize,
        k: Buf,
        v: Buf,
        kv_stride: usize,
        out: Buf,
        rows: usize,
        n_kv: usize,
        heads: usize,
        dk: usize,
        causal: Option<usize>,
    ) {
        self.gqa(
            q, q_stride, k, v, kv_stride, out, rows, n_kv, heads, heads, dk, causal,
        );
    }

    fn gqa(
        &mut self,
        q: Buf,
        q_stride: usize,
        k: Buf,
        v: Buf,
        kv_stride: usize,
        out: Buf,
        rows: usize,
        n_kv: usize,
        heads: usize,
        kv_heads: usize,
        dk: usize,
        causal: Option<usize>,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        let d = heads * dk;
        let d_kv = kv_heads * dk;
        assert!(kv_heads > 0 && heads.is_multiple_of(kv_heads), "gqa: heads");
        assert!(
            out.id != q.id && out.id != k.id && out.id != v.id,
            "gqa: in place"
        );
        let group = heads / kv_heads;
        let ks = self.ks;
        let par = Arc::clone(&self.par);

        let Ok((qs_id, qo, _)) = self.buf_loc(q) else {
            return;
        };
        let Ok((ks_id, ko, _)) = self.buf_loc(k) else {
            return;
        };
        let Ok((vs_id, vo, _)) = self.buf_loc(v) else {
            return;
        };
        let Ok((os_id, oo, _)) = self.buf_loc(out) else {
            return;
        };

        let q_len = if rows == 0 {
            0
        } else {
            (rows - 1) * q_stride + d
        };
        let kv_len = if n_kv == 0 {
            0
        } else {
            (n_kv - 1) * kv_stride + d_kv
        };

        let q_ptr = self.slabs[qs_id].as_ref().expect("alive").as_ptr();
        let k_ptr = self.slabs[ks_id].as_ref().expect("alive").as_ptr();
        let v_ptr = self.slabs[vs_id].as_ref().expect("alive").as_ptr();
        let o_ptr = self.slabs[os_id].as_mut().expect("alive").as_mut_ptr();

        let qs = unsafe { std::slice::from_raw_parts(q_ptr.add(qo) as *const f32, q_len) };
        let kb = unsafe { std::slice::from_raw_parts(k_ptr.add(ko) as *const f32, kv_len) };
        let vb = unsafe { std::slice::from_raw_parts(v_ptr.add(vo) as *const f32, kv_len) };
        let os = unsafe { std::slice::from_raw_parts_mut(o_ptr.add(oo) as *mut f32, rows * d) };

        let units = rows * heads;
        if units == 0 {
            self.note_cpu_fallback(t0);
            return;
        }
        if units * n_kv * dk < (1 << 16) || par.threads() == 1 {
            for u in 0..units {
                let (r, h) = (u / heads, u % heads);
                let kvh = h / group;
                let hi = match causal {
                    Some(p0) => p0 + r + 1,
                    None => n_kv,
                };
                if hi == 0 {
                    os[u * dk..(u + 1) * dk].fill(0.0);
                } else {
                    mha_row(
                        ks,
                        &qs[r * q_stride + h * dk..r * q_stride + (h + 1) * dk],
                        kb,
                        vb,
                        kv_stride,
                        kvh * dk,
                        hi,
                        &mut os[u * dk..(u + 1) * dk],
                    );
                }
            }
        } else {
            let slots = Slots::new(os, &vec![dk; units]);
            par.run(units, &|u| {
                let Some(dst) = slots.take(u) else { return };
                let (r, h) = (u / heads, u % heads);
                let kvh = h / group;
                let hi = match causal {
                    Some(p0) => p0 + r + 1,
                    None => n_kv,
                };
                if hi == 0 {
                    dst.fill(0.0);
                } else {
                    mha_row(
                        ks,
                        &qs[r * q_stride + h * dk..r * q_stride + (h + 1) * dk],
                        kb,
                        vb,
                        kv_stride,
                        kvh * dk,
                        hi,
                        dst,
                    );
                }
            });
        }
        self.note_cpu_fallback(t0);
    }

    fn conv2d_s2_relu(
        &mut self,
        x: Buf,
        out: Buf,
        t_in: usize,
        f_in: usize,
        w: &Weight,
        bias: &Weight,
    ) {
        self.conv2d_s2_lead(x, out, t_in, f_in, w, bias, 1, Act::Relu);
    }

    fn conv2d_s2_silu(
        &mut self,
        x: Buf,
        out: Buf,
        t_in: usize,
        f_in: usize,
        w: &Weight,
        bias: &Weight,
    ) {
        self.conv2d_s2_lead(x, out, t_in, f_in, w, bias, 1, Act::Silu);
    }

    fn dwconv2d_s2(
        &mut self,
        x: Buf,
        out: Buf,
        t_in: usize,
        f_in: usize,
        c: usize,
        w: &Weight,
        bias: &Weight,
    ) {
        self.dwconv2d_s2_lead(x, out, t_in, f_in, c, w, bias, 1);
    }

    fn conv2d_s2_relu_causal(
        &mut self,
        x: Buf,
        out: Buf,
        t_in: usize,
        f_in: usize,
        w: &Weight,
        bias: &Weight,
    ) {
        self.conv2d_s2_lead(x, out, t_in, f_in, w, bias, 2, Act::Relu);
    }

    fn dwconv2d_s2_causal(
        &mut self,
        x: Buf,
        out: Buf,
        t_in: usize,
        f_in: usize,
        c: usize,
        w: &Weight,
        bias: &Weight,
    ) {
        self.dwconv2d_s2_lead(x, out, t_in, f_in, c, w, bias, 2);
    }

    fn unfold1d(
        &mut self,
        x: Buf,
        out: Buf,
        t_in: usize,
        c: usize,
        k: usize,
        stride: usize,
        pad: usize,
        round_f16: bool,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        assert!(x.id != out.id && stride > 0);
        let t_out = conv_len(t_in, k, stride, pad);
        let par = Arc::clone(&self.par);
        let parts = self.parts(t_out, t_out * k * c);
        let Ok((xs, os)) = self.io_slices(x, t_in * c, out, t_out * k * c) else {
            return;
        };
        rows_mut(par.as_ref(), os, k * c, t_out, parts, &|first, chunk| {
            for (r, row) in chunk.chunks_mut(k * c).enumerate() {
                let base = (first + r) * stride;
                for q in 0..k {
                    let dst = &mut row[q * c..(q + 1) * c];
                    if base + q >= pad && base + q - pad < t_in {
                        let src = (base + q - pad) * c;
                        dst.copy_from_slice(&xs[src..src + c]);
                    } else {
                        dst.fill(0.0);
                    }
                    if round_f16 {
                        for v in dst.iter_mut() {
                            *v = kernels::f16_to_f32(kernels::f32_to_f16(*v));
                        }
                    }
                }
            }
        });
        self.note_cpu_fallback(t0);
    }

    fn copy_cols(
        &mut self,
        x: Buf,
        out: Buf,
        rows: usize,
        cols: usize,
        x_stride: usize,
        out_stride: usize,
        out_col: usize,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        assert!(x.id != out.id && cols <= x_stride && out_col + cols <= out_stride);
        if rows == 0 {
            self.note_cpu_fallback(t0);
            return;
        }
        let x_len = (rows - 1) * x_stride + cols;
        let Ok((xs, os)) = self.io_slices(x, x_len, out, rows * out_stride) else {
            return;
        };
        for r in 0..rows {
            os[r * out_stride + out_col..r * out_stride + out_col + cols]
                .copy_from_slice(&xs[r * x_stride..r * x_stride + cols]);
        }
        self.note_cpu_fallback(t0);
    }

    fn argmax_rows(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        assert!(x.id != out.id && cols > 0);
        let Ok((xs, os)) = self.io_slices(x, rows * cols, out, 2 * rows) else {
            return;
        };
        for r in 0..rows {
            let row = &xs[r * cols..(r + 1) * cols];
            let mut best = 0;
            for (j, &v) in row.iter().enumerate() {
                if v > row[best] {
                    best = j;
                }
            }
            os[2 * r] = best as f32;
            os[2 * r + 1] = 0.0;
        }
        self.note_cpu_fallback(t0);
    }

    fn im2col_k3(&mut self, x: Buf, out: Buf, t_in: usize, c: usize, stride: usize) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        let t_out = (t_in - 1) / stride + 1;
        let par = Arc::clone(&self.par);
        let parts = self.parts(t_out, t_out * c * 3);
        let Ok((xs, os)) = self.io_slices(x, t_in * c, out, t_out * 3 * c) else {
            return;
        };
        rows_mut(par.as_ref(), os, 3 * c, t_out, parts, &|first, chunk| {
            for (r, row) in chunk.chunks_mut(3 * c).enumerate() {
                let t = first + r;
                for k in 0..3 {
                    let src = t * stride + k;
                    if src >= 1 && src - 1 < t_in {
                        let xr = &xs[(src - 1) * c..src * c];
                        for ch in 0..c {
                            row[ch * 3 + k] = xr[ch];
                        }
                    } else {
                        for ch in 0..c {
                            row[ch * 3 + k] = 0.0;
                        }
                    }
                }
            }
        });
        self.note_cpu_fallback(t0);
    }

    fn gated_mul(
        &mut self,
        x: Buf,
        gate: Buf,
        out: Buf,
        rows: usize,
        cols: usize,
        x_stride: usize,
        gate_stride: usize,
        gate_col: usize,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        assert!(gate.id != out.id, "gated_mul: gate aliases out");
        if rows == 0 || cols == 0 {
            self.note_cpu_fallback(t0);
            return;
        }
        let par = Arc::clone(&self.par);
        let parts = self.parts(rows, rows * cols);
        let g_len = (rows - 1) * gate_stride + gate_col + cols;

        if x.id == out.id {
            assert!(
                x.off == out.off && x_stride == cols,
                "gated_mul: in-place stride mismatch"
            );
            let Ok((gs, os)) = self.io_slices(gate, g_len, out, rows * cols) else {
                return;
            };
            rows_mut(par.as_ref(), os, cols, rows, parts, &|first, chunk| {
                for (r, row) in chunk.chunks_mut(cols).enumerate() {
                    let gr = &gs[(first + r) * gate_stride + gate_col..];
                    for c in 0..cols {
                        row[c] *= 1.0 / (1.0 + (-gr[c]).exp());
                    }
                }
            });
        } else {
            let Ok((xs_id, xo, _)) = self.buf_loc(x) else {
                return;
            };
            let Ok((gs_id, go, _)) = self.buf_loc(gate) else {
                return;
            };
            let Ok((os_id, oo, _)) = self.buf_loc(out) else {
                return;
            };
            let x_len = (rows - 1) * x_stride + cols;
            let x_ptr = self.slabs[xs_id].as_ref().expect("alive").as_ptr();
            let g_ptr = self.slabs[gs_id].as_ref().expect("alive").as_ptr();
            let o_ptr = self.slabs[os_id].as_mut().expect("alive").as_mut_ptr();
            let xs = unsafe { std::slice::from_raw_parts(x_ptr.add(xo) as *const f32, x_len) };
            let gs = unsafe { std::slice::from_raw_parts(g_ptr.add(go) as *const f32, g_len) };
            let os =
                unsafe { std::slice::from_raw_parts_mut(o_ptr.add(oo) as *mut f32, rows * cols) };
            rows_mut(par.as_ref(), os, cols, rows, parts, &|first, chunk| {
                for (r, row) in chunk.chunks_mut(cols).enumerate() {
                    let xr = &xs[(first + r) * x_stride..];
                    let gr = &gs[(first + r) * gate_stride + gate_col..];
                    for c in 0..cols {
                        row[c] = xr[c] * (1.0 / (1.0 + (-gr[c]).exp()));
                    }
                }
            });
        }
        self.note_cpu_fallback(t0);
    }

    fn temporal_mean_add(&mut self, x: Buf, out: Buf, t: usize, c: usize, weight: &Weight) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        if t == 0 || c == 0 {
            self.note_cpu_fallback(t0);
            return;
        }
        let weights = Arc::clone(&self.weights);
        let w = weights.f32_slice(weight);
        let Ok((xs, os)) = self.io_slices(x, t * c, out, t * c) else {
            return;
        };
        FALLBACK_SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            let mean = &mut s[0];
            mean.clear();
            mean.resize(c, 0.0);
            for r in 0..t {
                let row = &xs[r * c..(r + 1) * c];
                for ch in 0..c {
                    mean[ch] += row[ch];
                }
            }
            let inv_t = 1.0 / (t as f32);
            for ch in 0..c {
                mean[ch] = mean[ch] * inv_t * w[ch];
            }
            for r in 0..t {
                let row = &mut os[r * c..(r + 1) * c];
                for ch in 0..c {
                    row[ch] += mean[ch];
                }
            }
        });
        self.note_cpu_fallback(t0);
    }

    fn unfold2d(
        &mut self,
        x: Buf,
        out: Buf,
        t_in: usize,
        f_in: usize,
        c: usize,
        stride: usize,
        pad_t_top: usize,
        pad_t_bot: usize,
        pad_f_left: usize,
        pad_f_right: usize,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        let t_out = (t_in + pad_t_top + pad_t_bot - 3) / stride + 1;
        let f_out = (f_in + pad_f_left + pad_f_right - 3) / stride + 1;
        let inner = 9 * c;
        let row_w = inner.div_ceil(8) * 8;
        let par = Arc::clone(&self.par);
        let parts = self.parts(t_out, t_out * f_out * row_w);
        let Ok((xs, os)) = self.io_slices(x, t_in * f_in * c, out, t_out * f_out * row_w) else {
            return;
        };
        rows_mut(
            par.as_ref(),
            os,
            f_out * row_w,
            t_out,
            parts,
            &|first, chunk| {
                for (r, t_slice) in chunk.chunks_mut(f_out * row_w).enumerate() {
                    let to = first + r;
                    for fo in 0..f_out {
                        let dst = &mut t_slice[fo * row_w..(fo + 1) * row_w];
                        for kt in 0..3 {
                            let ti = (to * stride + kt) as isize - pad_t_top as isize;
                            for kf in 0..3 {
                                let fi = (fo * stride + kf) as isize - pad_f_left as isize;
                                let cell = &mut dst[(kt * 3 + kf) * c..(kt * 3 + kf + 1) * c];
                                if ti >= 0
                                    && (ti as usize) < t_in
                                    && fi >= 0
                                    && (fi as usize) < f_in
                                {
                                    let src = ((ti as usize) * f_in + (fi as usize)) * c;
                                    cell.copy_from_slice(&xs[src..src + c]);
                                } else {
                                    cell.fill(0.0);
                                }
                            }
                        }
                        if row_w > inner {
                            dst[inner..row_w].fill(0.0);
                        }
                    }
                }
            },
        );
        self.note_cpu_fallback(t0);
    }

    fn dwconv2d_k3(
        &mut self,
        x: Buf,
        out: Buf,
        t: usize,
        f: usize,
        c: usize,
        pad_t_top: usize,
        pad_f_left: usize,
        w: &Weight,
        bias: &Weight,
    ) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        let weights = Arc::clone(&self.weights);
        let ws = weights.f32_slice(w);
        let bs = weights.f32_slice(bias);
        let par = Arc::clone(&self.par);
        let parts = self.parts(t, t * f * c * 9);
        let Ok((xs, os)) = self.io_slices(x, t * f * c, out, t * f * c) else {
            return;
        };
        rows_mut(par.as_ref(), os, f * c, t, parts, &|first, chunk| {
            for (r, t_slice) in chunk.chunks_mut(f * c).enumerate() {
                let to = first + r;
                for fo in 0..f {
                    let dst = &mut t_slice[fo * c..(fo + 1) * c];
                    dst.copy_from_slice(bs);
                    for kt in 0..3 {
                        let ti = (to + kt) as isize - pad_t_top as isize;
                        if ti < 0 || (ti as usize) >= t {
                            continue;
                        }
                        for kf in 0..3 {
                            let fi = (fo + kf) as isize - pad_f_left as isize;
                            if fi < 0 || (fi as usize) >= f {
                                continue;
                            }
                            let src = &xs[((ti as usize) * f + (fi as usize)) * c..];
                            let k = kt * 3 + kf;
                            for ch in 0..c {
                                dst[ch] += ws[ch * 9 + k] * src[ch];
                            }
                        }
                    }
                }
            }
        });
        self.note_cpu_fallback(t0);
    }

    fn transpose_last2(&mut self, x: Buf, out: Buf, batch: usize, m: usize, n: usize) {
        if !self.flush_before_cpu() {
            return;
        }
        let t0 = self.profile.then(Instant::now);
        let mn = m * n;
        let par = Arc::clone(&self.par);
        let parts = self.parts(batch, batch * mn);
        let Ok((xs, os)) = self.io_slices(x, batch * mn, out, batch * mn) else {
            return;
        };
        rows_mut(par.as_ref(), os, mn, batch, parts, &|first, chunk| {
            for (r, dst) in chunk.chunks_mut(mn).enumerate() {
                let src = &xs[(first + r) * mn..(first + r + 1) * mn];
                for i in 0..m {
                    for j in 0..n {
                        dst[j * m + i] = src[i * n + j];
                    }
                }
            }
        });
        self.note_cpu_fallback(t0);
    }

    fn take_profile(&mut self) -> String {
        let out = format!(
            "  hexagon_dsp        {:>8.2} ms {:>6} batches ({} ops)\n  hexagon_cpu_fb     {:>8.2} ms {:>6} ops\n",
            self.dsp_ms, self.stats.dsp_batches, self.stats.dsp_ops, self.cpu_ms, self.stats.cpu_fallback_ops
        );
        self.dsp_ms = 0.0;
        self.cpu_ms = 0.0;
        out
    }
}
